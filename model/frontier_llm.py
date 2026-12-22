"""
Frontier LLM, built from improved_llm.py. It brings together the architecture changes from
notebooks 10, 11, 12, 13, 15 and 16:

- Notebook 10: RMSNorm, SwiGLU and QK-norm.
- Notebook 11: Multi-head latent attention (MLA) with decoupled RoPE and a pre-allocated
  latent + RoPE-key cache.
- Notebook 12: Latent Mixture of Experts (top-k routed SwiGLU experts in a smaller latent space,
  one full-width shared SwiGLU expert, and the Switch load-balancing auxiliary loss).
- Notebook 13: Hybrid attention stack mixing Gated DeltaProduct linear attention layers with
  MLA softmax layers (default 3 linear to 1 softmax), with recurrent state caching for generation.
- Notebook 15: Manifold-constrained hyper-connections (mHC) wrapping each sublayer with
  Sinkhorn-Knopp doubly stochastic stream mixing.
- Notebook 16: Gated n-gram embedding lookups (Engram) placed in selected early layers, kept in
  RAM and carrying a tiny token-history buffer so cached generation matches uncached forward passes.
"""

import time

import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm


# Default hash coefficients for bigram (n=2) and trigram (n=3) lookup heads (notebook 16)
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
# Attention: MLA with decoupled RoPE + QK-norm (notebooks 10 & 11)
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

        # Content path: queries come straight from embeddings; keys and values are rebuilt from the latent
        self.query_projection = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.latent_down_projection = nn.Linear(input_dim, latent_dim, bias=False)
        self.key_up_projection = nn.Linear(latent_dim, output_dim, bias=qkv_bias)
        self.value_up_projection = nn.Linear(latent_dim, output_dim, bias=qkv_bias)

        # Position path: one small RoPE query per head, one shared RoPE key across all heads
        self.query_rope_projection = nn.Linear(input_dim, num_heads * rope_dim, bias=qkv_bias)
        self.key_rope_projection = nn.Linear(input_dim, rope_dim, bias=qkv_bias)

        # QK-norm (notebook 10) on both the content and position paths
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

        latent = self.latent_down_projection(embeddings)
        rope_key = self.apply_rope(self.k_rope_norm(self.key_rope_projection(embeddings)), start)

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

        # Content queries, keys and values
        queries = self.q_norm(split_heads(self.query_projection(embeddings), self.head_dim))
        keys = self.k_norm(split_heads(self.key_up_projection(latent), self.head_dim))
        values = split_heads(self.value_up_projection(latent), self.head_dim)

        # Position queries and shared key
        rope_queries = self.apply_rope(
            self.q_rope_norm(split_heads(self.query_rope_projection(embeddings), self.rope_dim)),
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
# Linear attention: Gated DeltaProduct with state cache (notebook 13)
# ---------------------------------------------------------------------------

class GatedDeltaProduct(nn.Module):
    """Linear attention with gated decay and n_householder delta-rule updates per token.

    Setting n_householder=1 gives Gated DeltaNet; n_householder > 1 gives Gated DeltaProduct.
    During cached generation, only the fixed-size (B, H, D, D) recurrent state is kept.
    """

    def __init__(self, d_model, n_heads, head_dim, n_householder=3):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_h = n_householder
        inner = n_heads * head_dim

        self.q_proj = nn.Linear(d_model, inner, bias=False)
        self.k_proj = nn.Linear(d_model, inner * n_householder, bias=False)
        self.v_proj = nn.Linear(d_model, inner * n_householder, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads * n_householder, bias=False)
        self.decay_proj = nn.Linear(d_model, n_heads, bias=False)
        self.gate_proj = nn.Linear(d_model, inner, bias=False)

        self.A_log = nn.Parameter(torch.zeros(n_heads))
        self.dt_bias = nn.Parameter(torch.full((n_heads,), -3.0))  # start with decay alpha near 1
        self.norm = nn.RMSNorm(head_dim)
        self.out_proj = nn.Linear(inner, d_model, bias=False)

        self.cached_state = None  # (B, H, D, D) when use_cache=True

    def reset_cache(self):
        self.cached_state = None

    def forward(self, x, use_cache=False):
        B, T, _ = x.shape
        H, D, N = self.n_heads, self.head_dim, self.n_h

        q = F.normalize(self.q_proj(x).view(B, T, H, D), dim=-1)
        k = F.normalize(self.k_proj(x).view(B, T, H, N, D), dim=-1)
        v = self.v_proj(x).view(B, T, H, N, D)
        beta = torch.sigmoid(self.beta_proj(x)).view(B, T, H, N)
        alpha = torch.exp(-self.A_log.exp() * F.softplus(self.decay_proj(x) + self.dt_bias))  # (B, T, H)

        if use_cache and self.cached_state is not None:
            state = self.cached_state
        else:
            state = x.new_zeros(B, H, D, D)

        outputs = []
        for t in range(T):
            state = alpha[:, t, :, None, None] * state
            for j in range(N):
                k_j = k[:, t, :, j]  # (B, H, D)
                v_old = torch.einsum("bhk,bhkv->bhv", k_j, state)
                update = beta[:, t, :, j, None] * (v[:, t, :, j] - v_old)
                state = state + torch.einsum("bhk,bhv->bhkv", k_j, update)
            outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state))

        if use_cache:
            self.cached_state = state.detach()

        out = torch.stack(outputs, dim=1)  # (B, T, H, D)
        gate = F.silu(self.gate_proj(x)).view(B, T, H, D)
        out = self.norm(out * gate)
        return self.out_proj(out.reshape(B, T, H * D))


def layer_pattern(num_layers, linear_per_softmax):
    """Build a hybrid layer schedule, e.g. 3 linear layers per 1 softmax layer."""
    if linear_per_softmax == 0:
        return ["softmax"] * num_layers
    period = linear_per_softmax + 1
    return ["softmax" if (i + 1) % period == 0 else "linear" for i in range(num_layers)]


# ---------------------------------------------------------------------------
# Feed-forward: SwiGLU + Latent MoE with shared expert (notebooks 10 & 12)
# ---------------------------------------------------------------------------

class SwiGLUExpert(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(input_dim, hidden_dim, bias=False)  # gate
        self.w2 = nn.Linear(input_dim, hidden_dim, bias=False)  # signal
        self.w3 = nn.Linear(hidden_dim, input_dim, bias=False)  # back to input_dim

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


def load_balancing_loss(probs, chosen, n_experts):
    """Switch Transformer load-balancing auxiliary loss (equals 1.0 when perfectly balanced)."""
    f = torch.bincount(chosen.flatten(), minlength=n_experts).to(probs.dtype) / chosen.numel()
    P = probs.mean(dim=(0, 1))
    return n_experts * (f * P).sum()


class LatentMoEFeedForward(nn.Module):
    """MoE feed-forward with SwiGLU experts in a smaller latent space plus a full-width shared expert."""

    def __init__(self, embedding_dim, expert_hidden_dim, latent_dim, n_experts=8, top_k=2):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(embedding_dim, n_experts, bias=False)
        self.down_projection = nn.Linear(embedding_dim, latent_dim, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(latent_dim, expert_hidden_dim) for _ in range(n_experts)]
        )
        self.up_projection = nn.Linear(latent_dim, embedding_dim, bias=False)
        self.shared_expert = SwiGLUExpert(embedding_dim, expert_hidden_dim)
        self.aux_loss = None

    def forward(self, embeddings):
        probs = self.router(embeddings).softmax(dim=-1)  # (B, T, n_experts)
        weights, chosen = torch.topk(probs, self.top_k)  # (B, T, top_k)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        self.aux_loss = load_balancing_loss(probs, chosen, self.n_experts)

        tokens = embeddings.reshape(-1, embeddings.shape[-1])
        latent_tokens = self.down_projection(tokens)
        weights_flat = weights.reshape(-1, self.top_k)
        chosen_flat = chosen.reshape(-1, self.top_k)

        latent_output = torch.zeros_like(latent_tokens)
        for index, expert in enumerate(self.experts):
            token_ids, slot = (chosen_flat == index).nonzero(as_tuple=True)
            if token_ids.numel() == 0:
                continue
            latent_output[token_ids] += weights_flat[token_ids, slot].unsqueeze(-1) * expert(
                latent_tokens[token_ids]
            )

        routed_out = self.up_projection(latent_output).view_as(embeddings)
        return routed_out + self.shared_expert(embeddings)


# ---------------------------------------------------------------------------
# Residual stream: Manifold-constrained hyper-connections (notebook 15)
# ---------------------------------------------------------------------------

def sinkhorn(raw, num_iters=20):
    """Project raw matrices onto doubly stochastic matrices via Sinkhorn-Knopp."""
    # Subtract row max before exp for numerical stability; row normalization cancels the shift.
    matrix = (raw - raw.amax(dim=-1, keepdim=True)).exp()
    for _ in range(num_iters):
        matrix = matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        matrix = matrix / matrix.sum(dim=-2, keepdim=True).clamp_min(1e-8)
    return matrix


class MHCLayer(nn.Module):
    """Wraps a sublayer f(x, *args, **kwargs) in an n-stream manifold-constrained hyper-connection."""

    def __init__(self, f, dim, n=4, num_iters=20):
        super().__init__()
        self.f = f
        self.n = n
        self.num_iters = num_iters

        self.norm = nn.RMSNorm(n * dim)
        self.to_pre = nn.Linear(n * dim, n, bias=False)
        self.to_post = nn.Linear(n * dim, n, bias=False)
        self.to_res = nn.Linear(n * dim, n * n, bias=False)

        self.alpha = nn.Parameter(torch.full((3,), 0.01))
        self.bias_pre = nn.Parameter(torch.zeros(n))
        self.bias_post = nn.Parameter(torch.zeros(n))
        self.bias_res = nn.Parameter(5.0 * torch.eye(n))

    def forward(self, x, *args, **kwargs):
        batch_size, num_tokens, n, dim = x.shape  # x: (B, T, n, C)
        flat = self.norm(x.reshape(batch_size, num_tokens, n * dim))

        pre = torch.sigmoid(self.alpha[0] * self.to_pre(flat) + self.bias_pre)          # (B, T, n)
        post = 2.0 * torch.sigmoid(self.alpha[1] * self.to_post(flat) + self.bias_post) # (B, T, n)
        res = sinkhorn(
            self.alpha[2] * self.to_res(flat).view(batch_size, num_tokens, n, n) + self.bias_res,
            self.num_iters,
        )                                                                               # (B, T, n, n)

        layer_input = (pre.unsqueeze(-1) * x).sum(dim=2)          # (B, T, C)
        layer_output = self.f(layer_input, *args, **kwargs)       # (B, T, C)
        return res @ x + post.unsqueeze(-1) * layer_output.unsqueeze(2)


# ---------------------------------------------------------------------------
# Conditional memory: Gated n-gram embeddings / Engram (notebook 16)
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

    def forward(self, token_ids, use_cache=False, return_hidden=False):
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
        self.aux_loss = sum(aux_losses) / len(aux_losses)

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
        inactive += (moe.n_experts - moe.top_k) * sum(p.numel() for p in moe.experts[0].parameters())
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
    # Hybrid attention (notebook 13) + MLA (notebook 11)
    "linear_per_softmax": 3,        # 3 linear layers per 1 softmax layer (set 0 for pure MLA)
    "linear_n_householder": 3,      # 3 = Gated DeltaProduct (1 = Gated DeltaNet)
    "mla_latent_dim": 96,           # Compressed KV latent size in softmax layers
    "mla_rope_dim": 32,             # Decoupled RoPE dimension per head
    # Latent MoE with SwiGLU experts (notebooks 10 & 12)
    "moe_n_experts": 8,             # Number of routed experts
    "moe_top_k": 2,                 # Routed experts active per token
    "moe_latent_dim": 128,          # Smaller width inside routed experts
    "moe_expert_hidden_dim": 512,   # Hidden width of each SwiGLU expert
    # Manifold-constrained hyper-connections (notebook 15)
    "mhc_streams": 4,               # Number of parallel residual streams
    "mhc_sinkhorn_iters": 20,       # Sinkhorn-Knopp iterations
    # Gated n-gram embeddings (notebook 16)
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
