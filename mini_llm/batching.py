"""Lots, périphérique et boucle d'entraînement réutilisable."""
import random
from .token_store import WindowStore
from .disk_corpus import DiskWindowStore
import torch
from torch.nn import functional as F

def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"

def resolve_device(target: str = "auto") -> str:
    if target not in ("auto", "cpu", "cuda"):
        raise ValueError("Périphérique invalide")
    if target == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA indisponible")
    return device() if target == "auto" else target

def batch(docs: list[list[int]] | WindowStore | DiskWindowStore, context: int, size: int, rng: random.Random, target: str) -> tuple[torch.Tensor, torch.Tensor]:
    if context <= 0 or size <= 0:
        raise ValueError("Contexte et lot positifs requis")
    if isinstance(docs, (WindowStore, DiskWindowStore)):
        if docs.context != context:
            raise ValueError("Contexte incompatible avec le magasin")
        t = torch.tensor(docs.sample(size, rng), device=target)
        return t[:, :-1], t[:, 1:]
    eligible = [d for d in docs if len(d) >= context+1]
    if not eligible:
        raise ValueError("Aucun document assez long pour le contexte")
    weights = [len(d)-context for d in eligible]
    rows = []
    for _ in range(size):
        d = rng.choices(eligible, weights=weights, k=1)[0]
        i = rng.randrange(len(d)-context)
        rows.append(d[i:i+context+1])
    t = torch.tensor(rows, device=target)
    return t[:, :-1], t[:, 1:]

def loss_for(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

