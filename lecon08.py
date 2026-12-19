"""Lots, périphérique et boucle d'entraînement réutilisable."""
import torch
from torch.nn import functional as F

def device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def batch(docs, context, size, rng, target):
    if context <= 0 or size <= 0:
        raise ValueError("Contexte et lot positifs requis")
    from token_store import WindowStore
    if isinstance(docs, WindowStore):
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

def loss_for(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

if __name__ == "__main__":
    import random
    from lecon06 import Model
    m = Model(256, context=8).to(device())
    x,y = batch([list(range(30))], 8, 2, random.Random(7), device())
    loss = loss_for(m,x,y)
    loss.backward()
    print(device(), loss.item())
