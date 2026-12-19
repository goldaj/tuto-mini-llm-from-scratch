"""Transformer causal minimal, initialisé aléatoirement."""
import torch
from torch import nn
from lecon05 import Attention

class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class Model(nn.Module):
    def __init__(self, vocab, context=128, dim=64, layers=2, heads=4):
        super().__init__()
        if min(vocab, context, dim, layers, heads) <= 0 or dim % heads:
            raise ValueError("Configuration invalide")
        self.context = context
        self.embedding = nn.Embedding(vocab, dim)
        self.position = nn.Embedding(context, dim)
        self.blocks = nn.Sequential(*(Block(dim, heads) for _ in range(layers)))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, vocab))
    def forward(self, ids):
        if ids.size(1) > self.context:
            raise ValueError("Contexte trop long")
        x = self.embedding(ids) + self.position(torch.arange(ids.size(1), device=ids.device))
        return self.head(self.blocks(x))

if __name__ == "__main__":
    torch.manual_seed(7)
    m = Model(256)
    print(m(torch.tensor([[1, 2, 3]])).shape)
    print("Paramètres :", sum(p.numel() for p in m.parameters()))
