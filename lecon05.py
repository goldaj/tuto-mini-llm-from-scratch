"""Attention entraînable : projections Q/K/V, gradient automatique."""
import torch
from torch import nn
from torch.nn import functional as F

class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 1):
        super().__init__()
        if heads <= 0 or dim <= 0 or dim % heads:
            raise ValueError("Dimension divisible par le nombre de têtes requise")
        self.heads = heads
        self.proj = nn.Linear(dim, dim)
        self.qkv = nn.Linear(dim, 3 * dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.with_cache(x)[0]

    def with_cache(self, x: torch.Tensor, cache=None):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        batch, length, dim = x.shape
        def split_heads(t):
            return t.reshape(batch, length, self.heads, dim // self.heads).transpose(1, 2)
        q, k, v = map(split_heads, (q, k, v))
        if cache is not None:
            if length != 1:
                raise ValueError("Le cache accepte un seul nouveau token")
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        # Avec un seul nouveau token, toutes les clés du cache sont passées.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        return self.proj(out.transpose(1, 2).reshape(batch, length, dim)), (k, v)

if __name__ == "__main__":
    torch.manual_seed(7)
    model = Attention(4)
    x = torch.randn(1, 5, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    for i in range(50):
        opt.zero_grad()
        loss = (model(x) - x).square().mean()
        loss.backward()
        opt.step()
    print("Perte de reconstruction :", loss.item())
