
import torch
import torch.nn as nn
from torch.nn import functional as F


class SelfAttentionHead(nn.Module):
    def __init__(self, head_size, n_embd, block_size, dropout):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len, channels = x.shape

        key = self.key(x)
        query = self.query(x)

        # Attention scores
        weights = query @ key.transpose(-2, -1)
        weights = weights * (key.shape[-1] ** -0.5)

        # Prevent the model from looking at future characters
        weights = weights.masked_fill(
            self.tril[:seq_len, :seq_len] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        value = self.value(x)
        output = weights @ value

        return output


class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads, head_size, n_embd, block_size, dropout):
        super().__init__()

        self.heads = nn.ModuleList([
            SelfAttentionHead(
                head_size=head_size,
                n_embd=n_embd,
                block_size=block_size,
                dropout=dropout
            )
            for _ in range(n_heads)
        ])

        self.projection = nn.Linear(n_heads * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        output = torch.cat([head(x) for head in self.heads], dim=-1)
        output = self.projection(output)
        return self.dropout(output)


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_heads, block_size, dropout):
        super().__init__()

        head_size = n_embd // n_heads

        self.attention = MultiHeadAttention(
            n_heads=n_heads,
            head_size=head_size,
            n_embd=n_embd,
            block_size=block_size,
            dropout=dropout
        )

        self.feed_forward = FeedForward(n_embd, dropout)

        self.layer_norm1 = nn.LayerNorm(n_embd)
        self.layer_norm2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.attention(self.layer_norm1(x))
        x = x + self.feed_forward(self.layer_norm2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        n_embd=128,
        n_heads=4,
        n_layers=4,
        block_size=128,
        dropout=0.1
    ):
        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)

        self.blocks = nn.Sequential(*[
            TransformerBlock(
                n_embd=n_embd,
                n_heads=n_heads,
                block_size=block_size,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(n_embd)
        self.language_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        batch_size, seq_len = idx.shape

        token_embeddings = self.token_embedding(idx)

        positions = torch.arange(
            seq_len,
            device=idx.device
        )

        position_embeddings = self.position_embedding(positions)

        x = token_embeddings + position_embeddings
        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.language_head(x)

        loss = None

        if targets is not None:
            batch_size, seq_len, vocab_size = logits.shape

            logits = logits.view(
                batch_size * seq_len,
                vocab_size
            )

            targets = targets.view(batch_size * seq_len)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=300, temperature=0.8):
        self.eval()

        for _ in range(max_new_tokens):
            idx_context = idx[:, -self.block_size:]

            logits, _ = self(idx_context)

            # Use predictions for the final position
            logits = logits[:, -1, :]

            # Control randomness
            logits = logits / max(temperature, 0.01)

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            idx = torch.cat((idx, next_token), dim=1)

        return idx
