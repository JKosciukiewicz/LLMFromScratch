import time

import tiktoken
import torch
import torch.nn as nn
from tqdm.auto import tqdm


# Attention mechanism
# Lets every token look at the tokens before it and pull in the information it needs.
class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, output_dim, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert output_dim % num_heads == 0, "output_dim must be divisible by num_heads"

        self.output_dim = output_dim
        self.num_heads = num_heads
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
        self.dropout = nn.Dropout(dropout)

        # Ones above the diagonal mark the future tokens that must stay hidden.
        # A buffer moves to the GPU with the model but isn't trained.
        self.register_buffer(
            "future_mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
            persistent=False
        )

    def forward(self, embeddings):
        batch_size, num_tokens, _ = embeddings.shape

        # (batch_size, num_tokens, output_dim) -> (batch_size, num_heads, num_tokens, head_dim)
        def split_heads(tensor):
            return tensor.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        queries = split_heads(self.query_projection(embeddings))
        keys = split_heads(self.key_projection(embeddings))
        values = split_heads(self.value_projection(embeddings))

        # How well each query matches each key: (batch_size, num_heads, num_tokens, num_tokens)
        attention_scores = queries @ keys.transpose(2, 3)

        # A score of -inf becomes a weight of 0 after softmax, so no token sees the future
        hidden = self.future_mask[:num_tokens, :num_tokens].bool()
        attention_scores = attention_scores.masked_fill(hidden, -torch.inf)

        # Turn scores into weights that add up to 1. Dividing by sqrt(head_dim) keeps
        # the scores small, otherwise softmax puts nearly all the weight on one token.
        attention_weights = torch.softmax(attention_scores / self.head_dim**0.5, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Each token's new vector is a weighted sum of the values
        context_vectors = attention_weights @ values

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

    def forward(self, embeddings):
        # Shape stays (batch_size, num_tokens, embedding_dim) the whole way through

        # Attention step. We keep a copy of the input and add it back at the end.
        # This "shortcut" helps gradients reach the early layers during training.
        shortcut = embeddings
        embeddings = self.attention_norm(embeddings)
        embeddings = self.attention(embeddings)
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
class BaseLLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        # One learned vector per word piece in the vocabulary
        self.token_embedding = nn.Embedding(config["vocab_size"], config["embedding_dim"])
        # One learned vector per position, so the model knows the word order
        self.position_embedding = nn.Embedding(config["context_length"], config["embedding_dim"])
        self.embedding_dropout = nn.Dropout(config["dropout_rate"])
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(config) for _ in range(config["num_layers"])]
        )
        self.final_norm = nn.LayerNorm(config["embedding_dim"])
        # Turns each token's vector into one score per vocabulary entry
        self.output_head = nn.Linear(config["embedding_dim"], config["vocab_size"], bias=False)

    def forward(self, token_ids):
        # token_ids: (batch_size, num_tokens)
        _, num_tokens = token_ids.shape

        token_vectors = self.token_embedding(token_ids)
        positions = torch.arange(num_tokens, device=token_ids.device)
        position_vectors = self.position_embedding(positions)

        # Each vector now says both what the token is and where it is
        embeddings = token_vectors + position_vectors
        embeddings = self.embedding_dropout(embeddings)
        embeddings = self.transformer_blocks(embeddings)
        embeddings = self.final_norm(embeddings)

        # Raw scores, called logits: (batch_size, num_tokens, vocab_size)
        logits = self.output_head(embeddings)
        return logits


# Writes text one token at a time, always picking the most likely next token
def generate_text_sample(model, token_ids, max_new_tokens, context_size):
    model.eval()  # disable dropout
    # token_ids holds the prompt: (batch_size, num_tokens). It grows by one each step.
    for _ in tqdm(range(max_new_tokens), desc="Generating"):

        # The model can only read context_size tokens, so keep the most recent ones
        context_ids = token_ids[:, -context_size:]

        # We aren't training, so there's no need to track gradients
        with torch.no_grad():
            logits = model(context_ids)

        # Only the last position predicts the token that comes next
        # (batch_size, num_tokens, vocab_size) -> (batch_size, vocab_size)
        next_token_logits = logits[:, -1, :]

        # Pick the token with the highest score
        next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)  # (batch_size, 1)

        # Add it to the text and go again
        token_ids = torch.cat((token_ids, next_token_id), dim=1)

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
    model = BaseLLM(BASE_CONFIG)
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
