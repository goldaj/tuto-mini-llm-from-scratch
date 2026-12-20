"""Lots, périphérique et boucle d'entraînement réutilisable."""
import argparse
import random
import torch
from mini_llm.batching import batch, device, resolve_device, loss_for

if __name__ == "__main__":
    from mini_llm.model import Model
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--context", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--target", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    if not 1 <= a.context < 30 or a.batch_size < 1:
        p.error("Contexte entre 1 et 29 et lot positif requis")
    try:
        target = resolve_device(a.target)
    except ValueError as exc:
        p.error(str(exc))
    torch.manual_seed(a.seed)
    m = Model(256, context=a.context).to(target)
    x,y = batch([list(range(30))], a.context, a.batch_size, random.Random(a.seed), target)
    print("Entrées :", x.tolist(), "\nCibles décalées :", y.tolist())
    print("Formes :", tuple(x.shape), tuple(y.shape))
    loss = loss_for(m,x,y)
    loss.backward()
    print(target, loss.item())
