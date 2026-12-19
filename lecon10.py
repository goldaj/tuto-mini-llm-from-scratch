"""Préentraînement depuis zéro, checkpoints et validation."""
import argparse
import random
from pathlib import Path
import os
import torch
from lecon06 import Model
from lecon07 import BPE
from lecon08 import batch, device, loss_for
from lecon09 import load, split

def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--context", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--output", default="mini_llm.pt")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    if min(a.steps, a.context, a.dim, a.layers, a.heads) <= 0 or a.dim % a.heads:
        p.error("Les paramètres numériques doivent être positifs")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    train,val,_ = split(load(a.corpus), a.seed)
    tok = BPE().fit([d["text"] for d in train])
    tr,va = [[tok.encode(d["text"]) for d in ds] for ds in (train,val)]
    cfg = dict(vocab=tok.model_vocab, context=a.context, dim=a.dim, layers=a.layers, heads=a.heads)
    m = Model(**cfg).to(device())
    opt = torch.optim.AdamW(m.parameters(), lr=0.001)
    for step in range(a.steps):
        m.train()
        opt.zero_grad()
        loss = loss_for(m,*batch(tr,a.context,4,rng,device()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        if step % 20 == 0 or step == a.steps-1:
            m.eval()
            with torch.no_grad():
                v = loss_for(m,*batch(va,a.context,4,random.Random(42),device()))
            print(step, "train", loss.item(), "validation", v.item())
    target = Path(a.output)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(dict(format_version=3, config=cfg, pairs=tok.pairs,
                    weights=m.state_dict(), seed=a.seed, steps=a.steps), temporary)
    os.replace(temporary, target)

if __name__ == "__main__":
    main()
