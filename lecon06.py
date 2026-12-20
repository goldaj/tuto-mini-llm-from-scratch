"""Transformer causal minimal, initialisé aléatoirement."""
import argparse
import torch
from mini_llm.model import Model, Block

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dim",type=int,default=64)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--heads",type=int,default=4)
    a = p.parse_args()
    torch.manual_seed(7)
    m = Model(256,dim=a.dim,layers=a.layers,heads=a.heads)
    print("Logits (lot, positions, vocabulaire) :", tuple(m(torch.tensor([[1, 2, 3]])).shape))
    print("Paramètres :", sum(p.numel() for p in m.parameters()))
