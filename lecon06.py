"""Transformer causal minimal, initialisé aléatoirement."""
import torch
from mini_llm.model import Model, Block

if __name__ == "__main__":
    torch.manual_seed(7)
    m = Model(256)
    print(m(torch.tensor([[1, 2, 3]])).shape)
    print("Paramètres :", sum(p.numel() for p in m.parameters()))
