"""
Improved LLM, built from base_llm.py. It adds a KV cache, fused attention and RoPE. The other
attention improvements from notebook 2.1 give no benefit at this model size, but they can be
applied too.

Changes compared with base_llm.py (marked ADDED / CHANGED in the code):

KV cache
- MultiHeadAttention keeps the keys and values of earlier tokens, so they're computed only once.
- The cache is allocated once for context_length tokens and filled slot by slot.
- reset_cache() empties it before a new text.
- use_cache is passed from ImprovedLLM through TransformerBlock to the attention.
- generate_text_sample reads the whole prompt first, then only the newest token. Past
  context_length the window slides, so the cache is rebuilt at every step.

Fused attention
- scaled_dot_product_attention replaces the hand-written scores, mask, softmax, dropout and
  weighted sum. The future_mask buffer and the nn.Dropout in attention are gone.
- On Apple GPUs (MPS) the call doesn't support dropout, so training there has no attention dropout.

RoPE (rotary position embedding, explained in notebook 1.1)
- Queries and keys are rotated by an angle that depends on the token's position, so attention
  sees how far apart two tokens are. Values are not rotated.
- The learned position_embedding is gone. ImprovedLLM adds no position information of its own.
- New tokens are rotated by their position after the cached ones, and the cache stores rotated keys.
- With an odd head_dim (765 / 5 = 153 in notebook 1.4), the last number of each head isn't rotated.

Sampling (notebook 1.5 explains it)
- generate_text_sample samples with temperature and top-k instead of always taking the top token,
  which made this small model loop. temperature=0 gives the old greedy behaviour.

Other
- transformer_blocks is a ModuleList instead of Sequential, so that use_cache can be passed in.
- ImprovedLLM.forward(return_hidden=True) also returns the vectors that go into the output head.
  Multi-token prediction (notebook 3.5) needs them.

The model has no position_embedding.weight, so a base_llm checkpoint doesn't load as it is and
this model has to be trained from scratch.
"""

import time

import tiktoken
import torch
import torch.nn as nn
from tqdm.auto import tqdm

# Attention mechanism
# Lets every token look at the tokens before it and pull in the information it needs.
class MultiHeadAttention(nn.Module):
    """Causal multi-head attention with a KV cache.

    CHANGED from base_llm: the scores, mask, softmax, dropout and weighted sum are now one call to
    PyTorch's scaled_dot_product_attention. The result is the same attention. The reason is speed
    and memory, mostly in training: the step-by-step version writes a (tokens x tokens) grid per
    head to memory several times, while the fused call can use kernels such as FlashAttention that
    never store the full grid.

    The KV cache is allocated once, with room for context_length tokens, and each new key and
    value is written into the next free slot. Growing it with torch.cat would copy the whole
    cache for every new token.
    """

    def __init__(self, input_dim, output_dim, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert output_dim % num_heads == 0, "output_dim must be divisible by num_heads"

        self.output_dim = output_dim
        self.num_heads = num_heads
        self.context_length = context_length    # ADDED -> how many tokens the cache has room for
        # The heads share the output between them, so each one works with a smaller slice
        self.head_dim = output_dim // num_heads

        # Each token gets three vectors:
        #   query: what this token is looking for
        #   key:   what this token offers, compared against other tokens' queries
        #   value: the information this token passes on
        self.query_projection = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.key_projection = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.value_projection = nn.Linear(input_dim, output_dim, bias=qkv_bias)

        # Mixes the results of all heads together
        self.output_projection = nn.Linear(output_dim, output_dim)
        self.dropout_rate = dropout    # CHANGED -> passed to the fused attention call

        # ADDED -> RoPE angles for every position. Each pair of numbers in a head turns at its own
        # speed, from fast to slow. An odd head_dim leaves the last number out.
        self.rotated_dim = self.head_dim // 2 * 2
        theta = 10_000 ** (-torch.arange(0, self.rotated_dim, 2) / self.rotated_dim)
        angles = torch.outer(torch.arange(context_length), theta)    # (context_length, rotated_dim / 2)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

        # ADDED -> keys and values of the tokens seen so far, filled when use_cache=True
        self.cached_keys = None      # (batch_size, num_heads, context_length, head_dim)
        self.cached_values = None
        self.cached_length = 0       # how many of the context_length slots are filled

    def reset_cache(self):    # ADDED -> forget the previous text
        self.cached_keys = None
        self.cached_values = None
        self.cached_length = 0

    def apply_rope(self, x, start):    # ADDED
        """Rotate x (batch_size, num_heads, num_tokens, head_dim), whose first token is at position start."""
        end = start + x.shape[2]
        cos = self.rope_cos[start:end].to(x.dtype)
        sin = self.rope_sin[start:end].to(x.dtype)
        first, second = x[..., :self.rotated_dim:2], x[..., 1:self.rotated_dim:2]    # the two halves of each pair
        rotated = torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2)
        return torch.cat((rotated, x[..., self.rotated_dim:]), dim=-1)    # plus the leftover number, if any

    def forward(self, embeddings, use_cache=False):    # CHANGED -> use_cache argument
        # With a cache, embeddings holds only the tokens the model hasn't seen yet
        batch_size, num_tokens, _ = embeddings.shape

        # (batch_size, num_tokens, output_dim) -> (batch_size, num_heads, num_tokens, head_dim)
        def split_heads(tensor):
            return tensor.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        queries = split_heads(self.query_projection(embeddings))
        keys = split_heads(self.key_projection(embeddings))
        values = split_heads(self.value_projection(embeddings))

        # ADDED -> RoPE: rotate queries and keys by their position, before the keys are cached
        start = self.cached_length if use_cache else 0
        assert start + num_tokens <= self.context_length, "text is longer than context_length"
        queries, keys = self.apply_rope(queries, start), self.apply_rope(keys, start)

        # ADDED -> write the new keys and values into the cache, then read everything filled so far
        if use_cache:
            if self.cached_keys is None:    # first call: reserve room for a full context
                shape = (batch_size, self.num_heads, self.context_length, self.head_dim)
                self.cached_keys = keys.new_empty(shape)    # same device and dtype as keys
                self.cached_values = values.new_empty(shape)
            end = self.cached_length + num_tokens
            self.cached_keys[:, :, self.cached_length:end] = keys
            self.cached_values[:, :, self.cached_length:end] = values
            self.cached_length = end
            keys = self.cached_keys[:, :, :end]    # a view of the filled part, nothing is copied
            values = self.cached_values[:, :, :end]

        # CHANGED -> one fused call instead of computing the scores and weights ourselves.
        # is_causal hides future tokens when queries and keys cover the same tokens. A single
        # new token on top of a cache may see everything, and is_causal=True would be wrong there.
        total_tokens = keys.shape[2]    # cached tokens plus new ones
        assert num_tokens in (1, total_tokens), "with a filled cache, pass one new token at a time"
        # PyTorch doesn't support dropout in this call on Apple GPUs (MPS), so attention dropout
        # is skipped there. The other dropout layers still work.
        use_dropout = self.training and queries.device.type != "mps"
        context_vectors = nn.functional.scaled_dot_product_attention(
            queries, keys, values,
            is_causal=num_tokens > 1,
            dropout_p=self.dropout_rate if use_dropout else 0.0,
        )

        # Put the heads back together
        context_vectors = context_vectors.transpose(1, 2).reshape(batch_size, num_tokens, self.output_dim)
        return self.output_projection(context_vectors)


# Feed forward block
# Processes each token on its own, after attention has shared information between them.
class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        embedding_dim = config["embedding_dim"]
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, 4*embedding_dim),  # expand to give the network more room
            nn.GELU(),                                  # non-linearity, lets it learn complex patterns
            nn.Linear(4*embedding_dim, embedding_dim),  # shrink back to the original size
        )

    def forward(self, embeddings):
        return self.layers(embeddings)


# Transformer block
# Attention followed by feed forward. The model stacks several of these.
class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = MultiHeadAttention(
            input_dim=config["embedding_dim"],
            output_dim=config["embedding_dim"],
            context_length=config["context_length"],
            num_heads=config["n_heads"],
            dropout=config["drop_rate"],
            qkv_bias=config["qkv_bias"]
        )
        self.feed_forward = FeedForward(config)
        # Layer norm rescales the values so that training stays stable
        self.attention_norm = nn.LayerNorm(config["embedding_dim"])
        self.feed_forward_norm = nn.LayerNorm(config["embedding_dim"])
        self.residual_dropout = nn.Dropout(config["residual_drop_rate"])

    def forward(self, embeddings, use_cache=False):    # CHANGED -> use_cache argument
        # Shape stays (batch_size, num_tokens, embedding_dim) the whole way through

        # Attention step. We keep a copy of the input and add it back at the end.
        # This "shortcut" helps gradients reach the early layers during training.
        shortcut = embeddings
        embeddings = self.attention_norm(embeddings)
        embeddings = self.attention(embeddings, use_cache)    # CHANGED
        embeddings = self.residual_dropout(embeddings)
        embeddings = embeddings + shortcut

        # Feed forward step, with its own shortcut
        shortcut = embeddings
        embeddings = self.feed_forward_norm(embeddings)
        embeddings = self.feed_forward(embeddings)
        embeddings = self.residual_dropout(embeddings)
        embeddings = embeddings + shortcut

        return embeddings


# The full model: token IDs go in, a score for every possible next token comes out
class ImprovedLLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        # One learned vector per word piece in the vocabulary
        self.token_embedding = nn.Embedding(config["vocab_size"], config["embedding_dim"])
        # CHANGED -> no position embedding here, RoPE adds positions inside attention
        self.embedding_dropout = nn.Dropout(config["dropout_rate"])
        # CHANGED -> ModuleList instead of Sequential, so we can pass use_cache to each block.
        # The weight names stay the same, so BaseLLM checkpoints still load.
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config["num_layers"])]
        )
        self.final_norm = nn.LayerNorm(config["embedding_dim"])
        # Turns each token's vector into one score per vocabulary entry
        self.output_head = nn.Linear(config["embedding_dim"], config["vocab_size"], bias=False)

    def reset_cache(self):    # ADDED -> call this before starting on a new text
        for block in self.transformer_blocks:
            block.attention.reset_cache()

    def forward(self, token_ids, use_cache=False, return_hidden=False):    # CHANGED -> use_cache, return_hidden
        # token_ids: (batch_size, num_tokens)
        # CHANGED -> only what each token is. Where it is gets added by RoPE in every block.
        embeddings = self.token_embedding(token_ids)
        embeddings = self.embedding_dropout(embeddings)
        for block in self.transformer_blocks:    # CHANGED
            embeddings = block(embeddings, use_cache)
        embeddings = self.final_norm(embeddings)

        # Raw scores, called logits: (batch_size, num_tokens, vocab_size)
        logits = self.output_head(embeddings)
        if return_hidden:    # ADDED -> also return the vectors before the output head, (batch_size, num_tokens, embedding_dim)
            return logits, embeddings
        return logits


def sample_next_token(logits, temperature=0.8, top_k=50):    # ADDED
    """Pick the next token from logits of shape (batch_size, vocab_size). Returns (batch_size, 1).

    Only the top_k highest scores can be picked. A lower temperature favours the best of them more,
    and temperature=0 always takes the top one (greedy decoding).
    """
    if temperature == 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    values, positions = torch.topk(logits.float() / temperature, top_k)
    choice = torch.multinomial(torch.softmax(values, dim=-1), num_samples=1)    # which of the top_k
    return positions.gather(-1, choice)                                        # its token ID


# Writes text one token at a time, sampling each next token
def generate_text_sample(model, token_ids, max_new_tokens, context_size, temperature=0.8, top_k=50):
    model.eval()  # disable dropout
    model.reset_cache()    # ADDED
    # token_ids holds the prompt: (batch_size, num_tokens). It grows by one each step.
    # ADDED -> the first pass reads the whole prompt, later ones only the newest token
    model_input = token_ids[:, -context_size:]
    for _ in tqdm(range(max_new_tokens), desc="Generating"):

        # We aren't training, so there's no need to track gradients
        with torch.no_grad():
            logits = model(model_input, use_cache=True)    # CHANGED

        # Only the last position predicts the token that comes next
        # (batch_size, num_tokens, vocab_size) -> (batch_size, vocab_size)
        next_token_logits = logits[:, -1, :]

        next_token_id = sample_next_token(next_token_logits, temperature, top_k)  # CHANGED (batch_size, 1)

        # Add it to the text and go again
        token_ids = torch.cat((token_ids, next_token_id), dim=1)

        # ADDED -> the model can only read context_size tokens. Past that the window slides,
        # and the cache has no free slot, so rebuild it from the latest tokens.
        if token_ids.shape[1] <= context_size:
            model_input = next_token_id
        else:
            model.reset_cache()
            model_input = token_ids[:, -context_size:]

    return token_ids


def main():
    BASE_CONFIG = {
        "vocab_size": 50257,        # Vocabulary size
        "context_length": 1024,     # Longest sequence the model can read
        "embedding_dim": 768,       # Size of each token's vector
        "n_heads": 12,              # Number of attention heads
        "num_layers": 12,           # Number of transformer blocks
        "dropout_rate": 0.1,        # Embedding dropout
        "drop_rate": 0.1,           # Attention dropout
        "residual_drop_rate": 0.1,  # Residual dropout
        "qkv_bias": False           # Bias in the query, key and value layers
    }

    torch.manual_seed(123)  # same random weights every run
    model = ImprovedLLM(BASE_CONFIG)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()  # disable dropout

    prompt = "Hello, I am"

    # Text -> token IDs, with an extra batch dimension in front
    tokenizer = tiktoken.get_encoding("gpt2")
    prompt_ids = tokenizer.encode(prompt)
    prompt_tensor = torch.tensor(prompt_ids, device=device).unsqueeze(0)

    print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
    print("\nInput text:", prompt)
    print("Encoded input text:", prompt_ids)
    print("prompt_tensor.shape:", prompt_tensor.shape)

    # The GPU runs in the background, so wait for it before reading the clock
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.time()

    output_ids = generate_text_sample(
        model=model,
        token_ids=prompt_tensor,
        max_new_tokens=200,
        context_size=BASE_CONFIG["context_length"]
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = time.time() - start_time

    # Token IDs -> text
    output_text = tokenizer.decode(output_ids.squeeze(0).tolist())

    print(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
    print("\nOutput:", output_ids)
    print("Output length:", len(output_ids[0]))
    print("Output text:", output_text)

    # Speed and memory use
    print(f"\nTime: {total_time:.2f} sec")
    num_new_tokens = output_ids.shape[1] - prompt_tensor.shape[1]
    print(f"{int(num_new_tokens/total_time)} tokens/sec")
    if torch.cuda.is_available():
        max_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"Max memory allocated: {max_memory_gb:.2f} GB")


if __name__ == "__main__":
    main()
