"""Transformer causal minimal, initialisé aléatoirement."""
import torch
from torch import nn
from .attention import Attention

class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.with_cache(x)[0]

    def with_cache(self, x: torch.Tensor, cache=None):
        attended, updated = self.attn.with_cache(self.norm1(x), cache)
        x = x + attended
        return x + self.mlp(self.norm2(x)), updated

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
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2 or not ids.numel():
            raise ValueError("Lot de tokens 2D non vide requis")
        if ids.size(1) > self.context:
            raise ValueError("Contexte trop long")
        x = self.embedding(ids) + self.position(torch.arange(ids.size(1), device=ids.device))
        return self.head(self.blocks(x))

    def with_cache(self, ids: torch.Tensor, caches=None):
        if ids.ndim != 2 or not ids.numel():
            raise ValueError("Lot de tokens 2D non vide requis")
        if caches is not None and len(caches) != len(self.blocks):
            raise ValueError("Nombre de caches invalide")
        offset = 0 if caches is None else caches[0][0].size(2)
        if offset + ids.size(1) > self.context:
            raise ValueError("Cache au-delà du contexte")
        x = self.embedding(ids) + self.position(torch.arange(offset, offset+ids.size(1), device=ids.device))
        updated = []
        for i, block in enumerate(self.blocks):
            x, cache = block.with_cache(x, None if caches is None else caches[i])
            updated.append(cache)
        return self.head(x), updated

