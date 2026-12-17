import torch
import torch.nn as nn


class SingleHeadSelfAttention(nn.Module):
    def __init__(self, embedding_dim, debug=False):
        super().__init__()
        self.debug = debug  # True prints every intermediate tensor
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

    def _log(self, name, tensor):
        if self.debug:
            print(f"{name}:\n{tensor}\n")

    def forward(self, x, mask=None):
        # x: (batch, sequence, embedding)
        # mask: (batch, sequence), True = real token, False = padding
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        self._log("Query", Q)
        self._log("Key", K)
        self._log("Value", V)

        key_dim = K.size(-1)
        scores = Q @ K.transpose(-2, -1) / (key_dim ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        self._log("Scores", scores)

        weights = torch.softmax(scores, dim=-1)
        self._log("Weights", weights)

        output = weights @ V
        self._log("Output", output)
        return output, weights


if __name__ == "__main__":
    x = torch.randn(2, 4, 8)
    attention = SingleHeadSelfAttention(embedding_dim=8)
    output, weights = attention(x)
    print("Output:", output.shape)    # (2, 4, 8)
    print("Weights:", weights.shape)  # (2, 4, 4)
