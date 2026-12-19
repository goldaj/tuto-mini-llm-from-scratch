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
    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        batch, length, dim = x.shape
        def split_heads(t):
            return t.reshape(batch, length, self.heads, dim // self.heads).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            split_heads(q), split_heads(k), split_heads(v), is_causal=True
        )
        return self.proj(out.transpose(1, 2).reshape(batch, length, dim))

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
