"""Attention entraînable : projections Q/K/V, gradient automatique."""
import torch
from mini_llm.attention import Attention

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
