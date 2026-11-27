
import torch
import torch.nn as nn
import math


class SingleHeadSelfAttention(nn.Module):

    def __init__(self, embedding_dim):
        super().__init__()

        # Layers to generate Query, Key and Value
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        #shape: (batch, sequence, embedding)

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        
        scores = torch.matmul(Q, K.transpose(-2, -1))

        
        scores = scores / math.sqrt(K.size(-1))

        
        weights = torch.softmax(scores, dim=-1)

        
        output = torch.matmul(weights, V)

        return output, weights


if __name__ == "__main__":

    x = torch.randn(2, 4, 8)

    attention = SingleHeadSelfAttention(embedding_dim=8)

    output, weights = attention(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Attention weights shape:", weights.shape)

    print("\nAttention weights:\n", weights)
    print("\nOutput:\n", output)

    print("\nWeights sum to 1:",
          torch.allclose(
              weights.sum(dim=-1),
              torch.ones_like(weights.sum(dim=-1))
          ))
