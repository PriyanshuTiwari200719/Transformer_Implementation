import math
import torch
import torch.nn as nn


class InputEmbedding(nn.Module):
    """Token embedding + fixed sinusoidal positional embedding."""

    def __init__(self, vocab_size, embedding_dim, pad_id=0, max_len=512):
        super().__init__()  # embedding_dim must be even
        self.token = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)

        position = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, embedding_dim, 2)
                        * (-math.log(10000.0) / embedding_dim))
        pe = torch.zeros(max_len, embedding_dim)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("positional", pe)

    def forward(self, ids):
        # ids: (batch, sequence) -> (batch, sequence, embedding)
        return self.token(ids) + self.positional[: ids.size(1)]
