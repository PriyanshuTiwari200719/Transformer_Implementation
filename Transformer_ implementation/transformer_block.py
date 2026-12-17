import torch
import torch.nn as nn

from attention import SingleHeadSelfAttention
from embeddings import InputEmbedding
from tokenizer import Tokenizer


class FeedForward(nn.Module):
    """Applied to each token independently: expand, activate, shrink."""

    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, hidden_dim=None, dropout=0.0):
        super().__init__()
        hidden_dim = hidden_dim or 4 * embedding_dim
        self.attention = SingleHeadSelfAttention(embedding_dim)
        self.ffn = FeedForward(embedding_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attended, weights = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attended))     # residual + LayerNorm
        x = self.norm2(x + self.dropout(self.ffn(x)))  # residual + LayerNorm
        return x, weights


if __name__ == "__main__":
    torch.manual_seed(42)
    sentence = input("Enter a sentence: ")
    tokenizer = Tokenizer([sentence])
    embedding = InputEmbedding(len(tokenizer), 8, tokenizer.pad_id)
    block = TransformerBlock(8)

    ids = torch.tensor([tokenizer.encode(sentence)])
    x = embedding(ids)
    output, weights = block(x, ids != tokenizer.pad_id)

    print("Token IDs:    ", ids.tolist())
    
    print("Input shape:  ", tuple(x.shape))
    print('x : ', x)
    print("Output shape: ", tuple(output.shape))
    print('output:', output)
    print("Weights shape:", tuple(weights.shape))
    print('weights : ', weights)
