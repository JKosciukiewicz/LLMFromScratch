"""
Frontier LLM, built from improved_llm.py. It brings together the architecture changes from
notebooks 3.1, 3.2, 3.3, 3.4, 3.6 and 3.7:

- Notebook 3.1: RMSNorm, SwiGLU and QK-norm.
- Notebook 3.2: Multi-head latent attention (MLA) with decoupled RoPE, fused projections and a
  pre-allocated latent + RoPE-key cache.
- Notebook 3.3: Latent Mixture of Experts (top-k routed SwiGLU experts in a smaller latent space,
  one full-width shared SwiGLU expert, and the Switch load-balancing auxiliary loss), using
  fused batched matmuls with no CPU-GPU syncs.
- Notebook 3.4: Hybrid attention stack mixing Gated DeltaProduct linear attention layers with
  MLA softmax layers (default 3 linear to 1 softmax). Training uses the chunkwise parallel WY
  form (chunk_size=64); cached generation uses the O(1) recurrent state update.
- Notebook 3.6: Manifold-constrained hyper-connections (mHC) wrapping each sublayer with
  Sinkhorn-Knopp doubly stochastic stream mixing and fused mix projections.
- Notebook 3.7: Gated n-gram embedding lookups (Engram) placed in selected early layers, kept in
  RAM and carrying a tiny token-history buffer so cached generation matches uncached forward passes.
"""

import time

import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm


# Default hash coefficients for bigram (n=2) and trigram (n=3) lookup heads (notebook 3.7)
DEFAULT_NGRAM_PRIMES = {
    2: [
        [2654435761, 2246822519],
        [3266489917, 668265263],
        [374761393, 2147483647],
        [1000000007, 998244353],
    ],
    3: [
        [2147483647, 1000000007, 998244353],
        [1073741789, 1610612741, 805306457],
        [402653189, 201326611, 100663319],
        [12582917, 25165843, 50331653],
    ],
}


# ---------------------------------------------------------------------------
# Attention: MLA with decoupled RoPE + QK-norm (notebooks 3.1 & 3.2)
# ---------------------------------------------------------------------------

class MultiHeadLatentAttention(nn.Module):
    """Multi-head latent attention with decoupled RoPE, QK-norm and a pre-allocated cache.

    Only one small latent vector and one shared rotated RoPE key are cached per token instead of
    full per-head keys and values.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        latent_dim,
        rope_dim,
        context_length,
        dropout,
        num_heads,
        qkv_bias=False,
    ):
        super().__init__()
        assert output_dim % num_heads == 0, "output_dim must be divisible by num_heads"
        assert rope_dim % 2 == 0, "RoPE rotates pairs of numbers, so rope_dim must be even"

        self.output_dim = output_dim
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads
        self.latent_dim = latent_dim
        self.rope_dim = rope_dim
        self.context_length = context_length
        self.dropout_rate = dropout

        # Fused input projection: content Q, KV latent, per-head RoPE Q, shared RoPE K
        self.in_splits = (output_dim, latent_dim, num_heads * rope_dim, rope_dim)
        self.in_proj = nn.Linear(input_dim, sum(self.in_splits), bias=qkv_bias)
        # Fused KV up-projection from latent
        self.kv_up_projection = nn.Linear(latent_dim, 2 * output_dim, bias=qkv_bias)

        # QK-norm (notebook 3.1) on both the content and position paths
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.q_rope_norm = nn.RMSNorm(rope_dim)
        self.k_rope_norm = nn.RMSNorm(rope_dim)

        self.output_projection = nn.Linear(output_dim, output_dim, bias=False)

        # Precomputed RoPE cos/sin tables for every position
        theta = 10_000 ** (-torch.arange(0, rope_dim, 2) / rope_dim)
        angles = torch.outer(torch.arange(context_length), theta)  # (context_length, rope_dim / 2)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

        # Pre-allocated cache slots filled when use_cache=True
        self.cached_latents = None    # (B, context_length, latent_dim)
        self.cached_rope_keys = None  # (B, context_length, rope_dim)
        self.cached_length = 0

    def reset_cache(self):
        self.cached_latents = None
        self.cached_rope_keys = None
        self.cached_length = 0

    def apply_rope(self, x, start):
        """Rotate x (..., num_tokens, rope_dim) starting at position start."""
        end = start + x.shape[-2]
        cos = self.rope_cos[start:end].to(x.dtype)
        sin = self.rope_sin[start:end].to(x.dtype)
        first, second = x[..., 0::2], x[..., 1::2]
        return torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2)

    def forward(self, embeddings, use_cache=False):
        batch_size, num_tokens, _ = embeddings.shape

        def split_heads(tensor, size):
            return tensor.view(batch_size, -1, self.num_heads, size).transpose(1, 2)

        start = self.cached_length if use_cache else 0
        assert start + num_tokens <= self.context_length, "text is longer than context_length"

        q_raw, latent, q_rope_raw, k_rope_raw = self.in_proj(embeddings).split(self.in_splits, dim=-1)
        rope_key = self.apply_rope(self.k_rope_norm(k_rope_raw), start)

        if use_cache:
            if self.cached_latents is None:
                self.cached_latents = latent.new_empty((batch_size, self.context_length, self.latent_dim))
                self.cached_rope_keys = rope_key.new_empty((batch_size, self.context_length, self.rope_dim))
            end = self.cached_length + num_tokens
            self.cached_latents[:, self.cached_length:end] = latent
            self.cached_rope_keys[:, self.cached_length:end] = rope_key
            self.cached_length = end
            latent = self.cached_latents[:, :end]
            rope_key = self.cached_rope_keys[:, :end]

        total_tokens = latent.shape[1]
        assert num_tokens in (1, total_tokens), "with a filled cache, pass one new token at a time"

        k_raw, v_raw = self.kv_up_projection(latent).chunk(2, dim=-1)
        queries = self.q_norm(split_heads(q_raw, self.head_dim))
        keys = self.k_norm(split_heads(k_raw, self.head_dim))
        values = split_heads(v_raw, self.head_dim)

        rope_queries = self.apply_rope(
            self.q_rope_norm(split_heads(q_rope_raw, self.rope_dim)),
            start,
        )
        rope_keys = rope_key.unsqueeze(1).expand(-1, self.num_heads, -1, -1)

        # Concatenate content and RoPE parts so fused SDPA computes both dot products in one call
        # with the exact (head_dim + rope_dim)**-0.5 scale factor.
        full_queries = torch.cat((queries, rope_queries), dim=-1)
        full_keys = torch.cat((keys, rope_keys), dim=-1)

        use_dropout = self.training and full_queries.device.type != "mps"
        context_vectors = F.scaled_dot_product_attention(
            full_queries,
            full_keys,
            values,
            is_causal=num_tokens > 1,
            dropout_p=self.dropout_rate if use_dropout else 0.0,
        )

        context_vectors = context_vectors.transpose(1, 2).reshape(batch_size, num_tokens, self.output_dim)
        return self.output_projection(context_vectors)


# ---------------------------------------------------------------------------
# Linear attention: Gated DeltaProduct with chunkwise parallel training (notebook 3.4)
# ---------------------------------------------------------------------------

class GatedDeltaProduct(nn.Module):
    """Linear attention with gated decay and n_householder delta-rule updates per token.

    Setting n_householder=1 gives Gated DeltaNet; n_householder > 1 gives Gated DeltaProduct.
    Training uses the chunkwise parallel WY form; cached generation uses the O(1) recurrent state.
    """

    def __init__(self, d_model, n_heads, head_dim, n_householder=3, chunk_size=64):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_h = n_householder
        self.chunk_size = chunk_size
        inner = n_heads * head_dim

        # Fused input projection for q, k, v, beta, decay, gate
        self.in_splits = (
            inner,                  # q
            inner * n_householder,  # k
            inner * n_householder,  # v
            n_heads * n_householder,# beta
            n_heads,                # decay
            inner,                  # gate
        )
        self.in_proj = nn.Linear(d_model, sum(self.in_splits), bias=False)

        self.A_log = nn.Parameter(torch.zeros(n_heads))
        self.dt_bias = nn.Parameter(torch.full((n_heads,), -3.0))  # start with decay alpha near 1
        self.norm = nn.RMSNorm(head_dim)
        self.out_proj = nn.Linear(inner, d_model, bias=False)

        # Cached chunk masks so they are not re-allocated every forward pass
        self.register_buffer(
            "strict_lower",
            torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=-1),
            persistent=False,
        )
        self.register_buffer(
            "lower",
            torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=0),
            persistent=False,
        )
        self.register_buffer(
            "chunk_eye",
            torch.eye(chunk_size, dtype=torch.float32),
            persistent=False,
        )

        self.cached_state = None  # (B, H, D, D) when use_cache=True

    def reset_cache(self):
        self.cached_state = None

    def _chunkwise_forward(self, q, k, v, beta, log_alpha):
        B, T, H, N, D = k.shape
        L = T * N
        orig_dtype = q.dtype

        k_seq = k.permute(0, 2, 1, 3, 4).reshape(B, H, L, D).float()
        v_seq = v.permute(0, 2, 1, 3, 4).reshape(B, H, L, D).float()
        beta_seq = beta.permute(0, 2, 1, 3).reshape(B, H, L).float()

        g_seq = k_seq.new_zeros(B, H, T, N)
        g_seq[:, :, :, 0] = log_alpha.permute(0, 2, 1).float()
        g_seq = g_seq.reshape(B, H, L)

        q_seq = k_seq.new_zeros(B, H, T, N, D)
        q_seq[:, :, :, -1, :] = q.permute(0, 2, 1, 3).float()
        q_seq = q_seq.reshape(B, H, L, D)

        C = min(self.chunk_size, L)
        pad = (C - (L % C)) % C
        if pad:
            k_seq = F.pad(k_seq, (0, 0, 0, pad))
            v_seq = F.pad(v_seq, (0, 0, 0, pad))
            q_seq = F.pad(q_seq, (0, 0, 0, pad))
            beta_seq = F.pad(beta_seq, (0, pad))
            g_seq = F.pad(g_seq, (0, pad))

        num_chunks = (L + pad) // C
        k_c = k_seq.view(B, H, num_chunks, C, D)
        v_c = v_seq.view(B, H, num_chunks, C, D)
        q_c = q_seq.view(B, H, num_chunks, C, D)
        beta_c = beta_seq.view(B, H, num_chunks, C)
        g_c = g_seq.view(B, H, num_chunks, C)

        G = g_c.cumsum(dim=-1)                                      # (B, H, num_chunks, C)
        G_diff = G.unsqueeze(-1) - G.unsqueeze(-2)                  # (B, H, num_chunks, C, C)

        strict_lower = self.strict_lower[:C, :C]
        lower = self.lower[:C, :C]
        eye = self.chunk_eye[:C, :C]

        # Unit lower triangular system (I + A) [W, U0] = [beta * exp(G) * k, beta * v]
        decay_strict = G_diff.masked_fill(~strict_lower, -1e9).exp() * strict_lower
        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        M = eye + beta_c.unsqueeze(-1) * decay_strict * kk

        rhs = torch.cat(((beta_c * G.exp()).unsqueeze(-1) * k_c, beta_c.unsqueeze(-1) * v_c), dim=-1)
        sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
        W, U0 = sol[..., :D], sol[..., D:]

        decay_lower = G_diff.masked_fill(~lower, -1e9).exp() * lower
        qk_attn = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_lower
        q_decayed = q_c * G.exp().unsqueeze(-1)
        G_end = G[..., -1:]
        k_to_end = k_c * (G_end - G).exp().unsqueeze(-1)
        chunk_decay = G_end.exp().unsqueeze(-1)

        state = k_seq.new_zeros(B, H, D, D)
        outs = []
        for c in range(num_chunks):
            U = U0[:, :, c] - torch.matmul(W[:, :, c], state)
            outs.append(torch.matmul(q_decayed[:, :, c], state) + torch.matmul(qk_attn[:, :, c], U))
            state = chunk_decay[:, :, c] * state + torch.matmul(k_to_end[:, :, c].transpose(-1, -2), U)

        out = torch.cat(outs, dim=2)[:, :, :L, :]
        out = out.view(B, H, T, N, D)[:, :, :, -1, :]               # read after all N updates
        return out.permute(0, 2, 1, 3).to(orig_dtype)               # (B, T, H, D)

    def forward(self, x, use_cache=False):
        B, T, _ = x.shape
        H, D, N = self.n_heads, self.head_dim, self.n_h

        q_raw, k_raw, v_raw, beta_raw, decay_raw, gate_raw = self.in_proj(x).split(self.in_splits, dim=-1)
        q = F.normalize(q_raw.view(B, T, H, D), dim=-1)
        k = F.normalize(k_raw.view(B, T, H, N, D), dim=-1)
        v = v_raw.view(B, T, H, N, D)
        beta = torch.sigmoid(beta_raw).view(B, T, H, N)
        log_alpha = -self.A_log.exp() * F.softplus(decay_raw + self.dt_bias)  # (B, T, H)

        if not use_cache:
            out = self._chunkwise_forward(q, k, v, beta, log_alpha)
        else:
            alpha = log_alpha.exp()
            state = self.cached_state if self.cached_state is not None else x.new_zeros(B, H, D, D)
            outputs = []
            for t in range(T):
                state = alpha[:, t, :, None, None] * state
                for j in range(N):
                    k_j = k[:, t, :, j].unsqueeze(-2)  # (B, H, 1, D)
                    v_old = torch.matmul(k_j, state).squeeze(-2)
                    update = beta[:, t, :, j, None] * (v[:, t, :, j] - v_old)
                    state = state + torch.matmul(k_j.transpose(-1, -2), update.unsqueeze(-2))
                outputs.append(torch.matmul(q[:, t].unsqueeze(-2), state).squeeze(-2))
            self.cached_state = state.detach()
            out = torch.stack(outputs, dim=1)  # (B, T, H, D)

        gate = F.silu(gate_raw).view(B, T, H, D)
        out = self.norm(out * gate)
        return self.out_proj(out.reshape(B, T, H * D))


def layer_pattern(num_layers, linear_per_softmax):
    """Build a hybrid layer schedule, e.g. 3 linear layers per 1 softmax layer."""
    if linear_per_softmax == 0:
        return ["softmax"] * num_layers
    period = linear_per_softmax + 1
    return ["softmax" if (i + 1) % period == 0 else "linear" for i in range(num_layers)]


# ---------------------------------------------------------------------------
# Feed-forward: SwiGLU + Latent MoE with shared expert (notebooks 3.1 & 3.3)
# ---------------------------------------------------------------------------

class SwiGLUExpert(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.w12 = nn.Linear(input_dim, 2 * hidden_dim, bias=False)  # fused gate + signal
        self.w3 = nn.Linear(hidden_dim, input_dim, bias=False)       # back to input_dim

    def forward(self, x):
        gate, signal = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * signal)


def load_balancing_loss(probs, chosen, n_experts):
    """Switch Transformer load-balancing auxiliary loss (equals 1.0 when perfectly balanced)."""
    # one_hot + mean avoids torch.bincount CPU-GPU syncs
    f = F.one_hot(chosen, n_experts).to(probs.dtype).mean(dim=(0, 1, 2))
    P = probs.mean(dim=(0, 1))
    return n_experts * (f * P).sum()


class LatentMoEFeedForward(nn.Module):
    """MoE feed-forward with SwiGLU experts in a smaller latent space plus a full-width shared expert.

    All routed experts run via fused batched matmuls (torch.bmm) with stacked weights, avoiding the
    per-expert .nonzero() CPU-GPU synchronizations of the educational loop.
    """

    def __init__(self, embedding_dim, expert_hidden_dim, latent_dim, n_experts=8, top_k=2):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.latent_dim = latent_dim
        self.expert_hidden_dim = expert_hidden_dim

        self.router = nn.Linear(embedding_dim, n_experts, bias=False)
        self.down_projection = nn.Linear(embedding_dim, latent_dim, bias=False)
        # Fused gate + signal weights (E, L, 2*H) and down weights (E, H, L)
        self.expert_w12 = nn.Parameter(torch.empty(n_experts, latent_dim, 2 * expert_hidden_dim))
        self.expert_w3 = nn.Parameter(torch.empty(n_experts, expert_hidden_dim, latent_dim))
        for p in (self.expert_w12, self.expert_w3):
            nn.init.normal_(p, mean=0.0, std=0.02)

        self.up_projection = nn.Linear(latent_dim, embedding_dim, bias=False)
        self.shared_expert = SwiGLUExpert(embedding_dim, expert_hidden_dim)
        self.aux_loss = None

    def forward(self, embeddings):
        B, T, _ = embeddings.shape
        probs = self.router(embeddings).softmax(dim=-1)          # (B, T, E)
        top_weights, chosen = torch.topk(probs, self.top_k)      # (B, T, top_k)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
        self.aux_loss = load_balancing_loss(probs, chosen, self.n_experts)

        sparse_weights = torch.zeros_like(probs).scatter_(-1, chosen, top_weights)  # (B, T, E)

        latent_tokens = self.down_projection(embeddings).reshape(-1, self.latent_dim)  # (N, L)
        x_exp = latent_tokens.unsqueeze(0).expand(self.n_experts, -1, -1)              # (E, N, L)
        gate, signal = torch.bmm(x_exp, self.expert_w12).chunk(2, dim=-1)              # each (E, N, H)
        expert_outs = torch.bmm(F.silu(gate) * signal, self.expert_w3)                 # (E, N, L)

        w = sparse_weights.reshape(-1, self.n_experts).transpose(0, 1).unsqueeze(-1)   # (E, N, 1)
        latent_output = (expert_outs * w).sum(dim=0)                                   # (N, L)

        routed_out = self.up_projection(latent_output).view(B, T, -1)
        return routed_out + self.shared_expert(embeddings)


# ---------------------------------------------------------------------------
# Residual stream: Manifold-constrained hyper-connections (notebook 3.6)
# ---------------------------------------------------------------------------

def sinkhorn(raw, num_iters=10):
    """Project raw matrices onto doubly stochastic matrices via Sinkhorn-Knopp."""
    # Subtract row max before exp for numerical stability; row normalization cancels the shift.
    matrix = (raw - raw.amax(dim=-1, keepdim=True)).exp()
    for _ in range(num_iters):
        matrix = matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        matrix = matrix / matrix.sum(dim=-2, keepdim=True).clamp_min(1e-8)
    return matrix


class MHCLayer(nn.Module):
    """Wraps a sublayer f(x, *args, **kwargs) in an n-stream manifold-constrained hyper-connection."""

    def __init__(self, f, dim, n=4, num_iters=10):
        super().__init__()
        self.f = f
        self.n = n
        self.num_iters = num_iters

        self.norm = nn.RMSNorm(n * dim)
        self.mix_splits = (n, n, n * n)
        self.to_mix = nn.Linear(n * dim, sum(self.mix_splits), bias=False)

        self.alpha = nn.Parameter(torch.full((3,), 0.01))
        self.bias_pre = nn.Parameter(torch.zeros(n))
        self.bias_post = nn.Parameter(torch.zeros(n))
        self.bias_res = nn.Parameter(5.0 * torch.eye(n))

    def forward(self, x, *args, **kwargs):
        batch_size, num_tokens, n, dim = x.shape  # x: (B, T, n, C)
        flat = self.norm(x.reshape(batch_size, num_tokens, n * dim))
        pre_raw, post_raw, res_raw = self.to_mix(flat).split(self.mix_splits, dim=-1)

        pre = torch.sigmoid(self.alpha[0] * pre_raw + self.bias_pre)            # (B, T, n)
        post = 2.0 * torch.sigmoid(self.alpha[1] * post_raw + self.bias_post)   # (B, T, n)
        res = sinkhorn(
            self.alpha[2] * res_raw.view(batch_size, num_tokens, n, n) + self.bias_res,
            self.num_iters,
        )                                                                       # (B, T, n, n)

        layer_input = (pre.unsqueeze(-1) * x).sum(dim=2)                        # (B, T, C)
        layer_output = self.f(layer_input, *args, **kwargs)                     # (B, T, C)
        return res @ x + post.unsqueeze(-1) * layer_output.unsqueeze(2)


# ---------------------------------------------------------------------------
# Conditional memory: Gated n-gram embeddings / Engram (notebook 3.7)
# ---------------------------------------------------------------------------

def hash_ngrams(token_ids, n, table_size, coeffs):
    T = token_ids.shape[1]
    hashed = torch.zeros_like(token_ids)
    padded = F.pad(token_ids, (n - 1, 0), value=0)
    for k in range(n):
        split = padded[:, k : k + T]
        hashed = hashed + split * coeffs[k]
    return hashed % table_size


class NgramEmbeddingLayer(nn.Module):
    """Hashed n-gram lookup tables with the Engram gate, kept in RAM.

    During cached generation, keeps the last (max_n - 1) token IDs so single-token steps hash the
    exact same n-grams as a full uncached forward pass.
    """

    def __init__(self, embedding_dim, table_size, head_dim, head_primes_by_order):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.table_size = table_size
        self.head_specs = [
            (n, coeffs)
            for n, primes_list in head_primes_by_order.items()
            for coeffs in primes_list
        ]
        self.max_n = max(n for n, _ in self.head_specs)
        self.tables = nn.ModuleList(
            [nn.Embedding(table_size, head_dim) for _ in self.head_specs]
        )

        d_ngram = len(self.head_specs) * head_dim
        self.key_proj = nn.Linear(d_ngram, embedding_dim, bias=False)
        self.val_proj = nn.Linear(d_ngram, embedding_dim, bias=False)
        self.norm_h = nn.RMSNorm(embedding_dim)
        self.norm_k = nn.RMSNorm(embedding_dim)

        self.cached_tail = None  # (B, <= max_n - 1) last tokens seen when use_cache=True

    def reset_cache(self):
        self.cached_tail = None

    def forward(self, h, token_ids, use_cache=False):
        if use_cache and self.max_n > 1:
            if self.cached_tail is not None:
                full_ids = torch.cat((self.cached_tail, token_ids), dim=1)
                prefix_len = self.cached_tail.shape[1]
            else:
                full_ids = token_ids
                prefix_len = 0
            self.cached_tail = full_ids[:, -(self.max_n - 1):].detach()
        else:
            full_ids = token_ids
            prefix_len = 0

        looked_up = []
        for (n, coeffs), table in zip(self.head_specs, self.tables):
            idx = hash_ngrams(full_ids, n, self.table_size, coeffs)[:, prefix_len:]
            looked_up.append(table(idx))  # (B, T, head_dim)

        e = torch.cat(looked_up, dim=-1)  # (B, T, d_ngram)
        k = self.key_proj(e)
        v = self.val_proj(e)

        score = (self.norm_h(h) * self.norm_k(k)).sum(dim=-1, keepdim=True) / (self.embedding_dim ** 0.5)
        gate = torch.sigmoid(score)
        return gate * v


# ---------------------------------------------------------------------------
# Transformer block and full FrontierLLM
# ---------------------------------------------------------------------------

class Sublayer(nn.Module):
    """Pre-RMSNorm -> module -> residual dropout, wrapped by MHCLayer."""

    def __init__(self, dim, module, dropout_rate):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.module = module
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, *args, **kwargs):
        return self.dropout(self.module(self.norm(x), *args, **kwargs))


class FrontierBlock(nn.Module):
    def __init__(self, config, attention_kind, use_ngram=False):
        super().__init__()
        dim = config["embedding_dim"]
        n_streams = config["mhc_streams"]
        sinkhorn_iters = config["mhc_sinkhorn_iters"]
        res_drop = config["residual_drop_rate"]

        # Optional gated n-gram lookup before attention
        if use_ngram:
            self.ngram = NgramEmbeddingLayer(
                embedding_dim=dim,
                table_size=config["ngram_table_size"],
                head_dim=config["ngram_head_dim"],
                head_primes_by_order=config.get("ngram_primes", DEFAULT_NGRAM_PRIMES),
            )
            self.ngram_mhc = MHCLayer(
                Sublayer(dim, self.ngram, res_drop), dim, n=n_streams, num_iters=sinkhorn_iters
            )
        else:
            self.ngram = None
            self.ngram_mhc = None

        # Attention: either MLA (softmax) or Gated DeltaProduct (linear)
        self.attention_kind = attention_kind
        if attention_kind == "softmax":
            self.attention = MultiHeadLatentAttention(
                input_dim=dim,
                output_dim=dim,
                latent_dim=config["mla_latent_dim"],
                rope_dim=config["mla_rope_dim"],
                context_length=config["context_length"],
                dropout=config["drop_rate"],
                num_heads=config["n_heads"],
                qkv_bias=config["qkv_bias"],
            )
        else:
            self.attention = GatedDeltaProduct(
                d_model=dim,
                n_heads=config["n_heads"],
                head_dim=dim // config["n_heads"],
                n_householder=config["linear_n_householder"],
                chunk_size=config.get("linear_chunk_size", 64),
            )
        self.attention_mhc = MHCLayer(
            Sublayer(dim, self.attention, res_drop), dim, n=n_streams, num_iters=sinkhorn_iters
        )

        # Feed-forward: Latent MoE with SwiGLU experts + shared expert
        self.feed_forward = LatentMoEFeedForward(
            embedding_dim=dim,
            expert_hidden_dim=config["moe_expert_hidden_dim"],
            latent_dim=config["moe_latent_dim"],
            n_experts=config["moe_n_experts"],
            top_k=config["moe_top_k"],
        )
        self.feed_forward_mhc = MHCLayer(
            Sublayer(dim, self.feed_forward, res_drop), dim, n=n_streams, num_iters=sinkhorn_iters
        )

    def reset_cache(self):
        self.attention.reset_cache()
        if self.ngram is not None:
            self.ngram.reset_cache()

    def forward(self, streams, token_ids, use_cache=False):
        if self.ngram_mhc is not None:
            streams = self.ngram_mhc(streams, token_ids, use_cache=use_cache)
        streams = self.attention_mhc(streams, use_cache=use_cache)
        streams = self.feed_forward_mhc(streams)
        return streams, self.feed_forward.aux_loss


class FrontierLLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n_streams = config["mhc_streams"]
        self.pattern = layer_pattern(config["num_layers"], config["linear_per_softmax"])
        self.gradient_checkpointing = config.get("gradient_checkpointing", False)
        ngram_layers = set(config["ngram_layers"])

        self.token_embedding = nn.Embedding(config["vocab_size"], config["embedding_dim"])
        self.embedding_dropout = nn.Dropout(config["dropout_rate"])
        self.transformer_blocks = nn.ModuleList(
            [
                FrontierBlock(config, attention_kind=kind, use_ngram=(i in ngram_layers))
                for i, kind in enumerate(self.pattern)
            ]
        )
        self.final_norm = nn.RMSNorm(config["embedding_dim"])
        self.output_head = nn.Linear(config["embedding_dim"], config["vocab_size"], bias=False)
        self.aux_loss = None  # mean MoE load-balancing loss from the last forward pass

    def reset_cache(self):
        for block in self.transformer_blocks:
            block.reset_cache()

    def forward(self, token_ids, use_cache=False, return_hidden=False, return_aux_loss=False):
        embeddings = self.embedding_dropout(self.token_embedding(token_ids))
        # Expand the single residual stream into n_streams parallel streams for mHC: (B, T, n, C)
        streams = embeddings.unsqueeze(2).repeat(1, 1, self.n_streams, 1)

        aux_losses = []
        for block in self.transformer_blocks:
            if self.training and self.gradient_checkpointing and not use_cache:
                streams, aux_loss = checkpoint(block, streams, token_ids, False, use_reentrant=False)
            else:
                streams, aux_loss = block(streams, token_ids, use_cache=use_cache)
            aux_losses.append(aux_loss)

        # Collapse the n_streams back to one vector per token before the final norm and head
        hidden = self.final_norm(streams.mean(dim=2))
        logits = self.output_head(hidden)
        mean_aux = sum(aux_losses) / len(aux_losses)
        self.aux_loss = mean_aux

        if return_aux_loss and return_hidden:
            return logits, hidden, mean_aux
        if return_aux_loss:
            return logits, mean_aux
        if return_hidden:
            return logits, hidden
        return logits


def sample_next_token(logits, temperature=0.8, top_k=50):
    """Pick the next token from logits of shape (batch_size, vocab_size). Returns (batch_size, 1)."""
    if temperature == 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    values, positions = torch.topk(logits.float() / temperature, top_k)
    choice = torch.multinomial(torch.softmax(values, dim=-1), num_samples=1)
    return positions.gather(-1, choice)


def generate_text_sample(model, token_ids, max_new_tokens, context_size, temperature=0.8, top_k=50):
    model.eval()
    model.reset_cache()
    model_input = token_ids[:, -context_size:]
    for _ in tqdm(range(max_new_tokens), desc="Generating"):
        with torch.no_grad():
            logits = model(model_input, use_cache=True)

        next_token_logits = logits[:, -1, :]
        next_token_id = sample_next_token(next_token_logits, temperature, top_k)
        token_ids = torch.cat((token_ids, next_token_id), dim=1)

        if token_ids.shape[1] <= context_size:
            model_input = next_token_id
        else:
            model.reset_cache()
            model_input = token_ids[:, -context_size:]

    return token_ids


def count_parameters(model):
    """Return (total_params, active_params_per_token)."""
    total = sum(p.numel() for p in model.parameters())
    inactive = 0
    for block in model.transformer_blocks:
        moe = block.feed_forward
        per_expert = (moe.expert_w12.numel() + moe.expert_w3.numel()) // moe.n_experts
        inactive += (moe.n_experts - moe.top_k) * per_expert
        if block.ngram is not None:
            # Each table only reads one row per token, not the whole table
            for table in block.ngram.tables:
                inactive += table.weight.numel() - table.embedding_dim
    return total, total - inactive


FRONTIER_CONFIG = {
    "vocab_size": 50257,            # GPT-2 vocabulary size
    "context_length": 512,          # Longest sequence the model can read
    "embedding_dim": 384,           # Width of each token vector
    "n_heads": 6,                   # Attention heads (head_dim = 64)
    "num_layers": 8,                # Transformer blocks (6 linear + 2 softmax at 3:1)
    "dropout_rate": 0.1,            # Embedding dropout
    "drop_rate": 0.1,               # Attention dropout
    "residual_drop_rate": 0.1,      # Sublayer residual dropout
    "qkv_bias": False,              # Bias in attention QKV projections
    # Hybrid attention (notebook 3.4) + MLA (notebook 3.2)
    "linear_per_softmax": 3,        # 3 linear layers per 1 softmax layer (set 0 for pure MLA)
    "linear_n_householder": 3,      # 3 = Gated DeltaProduct (1 = Gated DeltaNet)
    "linear_chunk_size": 64,        # Chunk size for parallel WY training
    "mla_latent_dim": 96,           # Compressed KV latent size in softmax layers
    "mla_rope_dim": 32,             # Decoupled RoPE dimension per head
    # Latent MoE with SwiGLU experts (notebooks 3.1 & 3.3)
    "moe_n_experts": 8,             # Number of routed experts
    "moe_top_k": 2,                 # Routed experts active per token
    "moe_latent_dim": 128,          # Smaller width inside routed experts
    "moe_expert_hidden_dim": 512,   # Hidden width of each SwiGLU expert
    # Manifold-constrained hyper-connections (notebook 3.6)
    "mhc_streams": 4,               # Number of parallel residual streams
    "mhc_sinkhorn_iters": 10,       # Sinkhorn-Knopp iterations (10 converges tightly for 4x4)
    # Gated n-gram embeddings (notebook 3.7)
    "ngram_layers": [1],            # 0-indexed block(s) with an n-gram lookup layer
    "ngram_table_size": 4096,       # Rows per hash table
    "ngram_head_dim": 32,           # Vector size per hash head
}


def main():
    torch.manual_seed(123)
    model = FrontierLLM(FRONTIER_CONFIG)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model.to(device)
    model.eval()

    total_params, active_params = count_parameters(model)
    print(f"Device: {device}")
    print(f"Layer pattern: {model.pattern}")
    print(f"Parameters: {total_params / 1e6:.2f}M total, {active_params / 1e6:.2f}M active per token")

    prompt = "Hello, I am"
    tokenizer = tiktoken.get_encoding("gpt2")
    prompt_ids = tokenizer.encode(prompt)
    prompt_tensor = torch.tensor(prompt_ids, device=device).unsqueeze(0)

    print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
    print("\nInput text:", prompt)
    print("Encoded input text:", prompt_ids)
    print("prompt_tensor.shape:", prompt_tensor.shape)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    start_time = time.time()

    output_ids = generate_text_sample(
        model=model,
        token_ids=prompt_tensor,
        max_new_tokens=50,
        context_size=FRONTIER_CONFIG["context_length"],
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    total_time = time.time() - start_time

    output_text = tokenizer.decode(output_ids.squeeze(0).tolist())

    print(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
    print("\nOutput:", output_ids)
    print("Output length:", len(output_ids[0]))
    print("Output text:", output_text)

    print(f"\nTime: {total_time:.2f} sec")
    num_new_tokens = output_ids.shape[1] - prompt_tensor.shape[1]
    print(f"{int(num_new_tokens / total_time)} tokens/sec")
    if device.type == "cuda":
        max_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"Max memory allocated: {max_memory_gb:.2f} GB")


if __name__ == "__main__":
    main()
