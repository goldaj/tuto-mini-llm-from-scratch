"""Attention entraînable : projections Q/K/V, gradient automatique."""
import argparse
import torch
from mini_llm.attention import Attention

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    if a.steps <= 0:
        p.error("Nombre de pas positif requis")
    torch.manual_seed(a.seed)
    model = Attention(4)
    x = torch.randn(1, 5, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    print("Entrée (lot, positions, dimension) :", tuple(x.shape))
    print("Perte initiale :", (model(x) - x).square().mean().item())
    for i in range(a.steps):
        opt.zero_grad()
        loss = (model(x) - x).square().mean()
        loss.backward()
        opt.step()
    print("Perte finale :", (model(x) - x).square().mean().item())
