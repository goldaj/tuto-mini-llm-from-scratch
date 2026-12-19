"""Attention entraînable : projections et positions, gradient automatique."""
import torch
from torch import nn

class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)
    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scores = q @ k.transpose(-2, -1) / q.size(-1)**0.5
        mask = torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device).triu(1)
        return scores.masked_fill(mask, float("-inf")).softmax(-1) @ v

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
