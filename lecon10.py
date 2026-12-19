"""Préentraînement depuis zéro, checkpoints et validation."""
import argparse
import random
from pathlib import Path
import os
import hashlib
import torch
from lecon06 import Model
from lecon07 import BPE
from lecon08 import batch, device, loss_for
from lecon09 import load, split, check_overlap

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
    p.add_argument("--resume")
    p.add_argument("--token-store", type=Path, help="Nouveau dossier de stockage tokenisé")
    p.add_argument("--audit-overlap", action="store_true")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--save-every", type=int, default=20)
    a = p.parse_args()
    if min(a.steps, a.context, a.dim, a.layers, a.heads, a.save_every) <= 0 or a.dim % a.heads:
        p.error("Les paramètres numériques doivent être positifs")
    if a.precision == "bf16" and (device() != "cuda" or not torch.cuda.is_bf16_supported()):
        p.error("BF16 nécessite un GPU CUDA compatible")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    with open(a.corpus, "rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        fingerprint = digest.hexdigest()
    train,val,test = split(load(a.corpus), a.seed)
    if a.audit_overlap:
        check_overlap((train,val,test))
    manifest = [[d["id"] for d in group] for group in (train,val,test)]
    tok = BPE().fit([d["text"] for d in train])
    if a.token_store:
        from token_store import WindowStore, write_store
        a.token_store.mkdir(parents=True, exist_ok=False)
        for name, group in (("train", train), ("validation", val)):
            write_store(a.token_store / name, (tok.encode(d["text"]) for d in group))
        tr = WindowStore(a.token_store / "train", a.context)
        va = WindowStore(a.token_store / "validation", a.context)
    else:
        tr,va = [[tok.encode(d["text"]) for d in ds] for ds in (train,val)]
    cfg = dict(vocab=tok.model_vocab, context=a.context, dim=a.dim, layers=a.layers, heads=a.heads)
    m = Model(**cfg).to(device())
    opt = torch.optim.AdamW(m.parameters(), lr=0.001)
    start = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=True)
        if (ck.get("stage") != "pretrain" or ck.get("format_version") != 3
                or ck.get("config") != cfg or ck.get("fingerprint") != fingerprint
                or ck.get("precision", "fp32") != a.precision
                or ck.get("seed") != a.seed or ck.get("manifest") != manifest
                or ck.get("pairs") != tok.pairs or ck.get("device") != device()):
            p.error("Checkpoint incompatible avec cette expérience")
        m.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        rng.setstate(ck["python_rng"])
        torch.set_rng_state(ck["torch_rng"])
        if device() == "cuda":
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start = ck["steps"]
    if start >= a.steps:
        p.error("--steps doit dépasser le nombre de pas déjà effectués")

    def save(step):
        target = Path(a.output)
        temporary = target.with_suffix(target.suffix + ".tmp")
        torch.save(dict(format_version=3, stage="pretrain", config=cfg,
                        pairs=tok.pairs, weights=m.state_dict(), seed=a.seed,
                        steps=step, optimizer=opt.state_dict(), fingerprint=fingerprint,
                        manifest=manifest, device=device(), precision=a.precision, python_rng=rng.getstate(),
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device()=="cuda" else []),
                   temporary)
        os.replace(temporary, target)

    for step in range(start, a.steps):
        m.train()
        opt.zero_grad()
        with torch.autocast(device_type=device(), dtype=torch.bfloat16, enabled=a.precision=="bf16"):
            loss = loss_for(m,*batch(tr,a.context,4,rng,device()))
        if not torch.isfinite(loss):
            raise FloatingPointError("Perte non finie : entraînement interrompu")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1., error_if_nonfinite=True)
        opt.step()
        if step % 20 == 0 or step == a.steps-1:
            m.eval()
            with torch.no_grad():
                v = loss_for(m,*batch(va,a.context,4,random.Random(42),device()))
            print(step, "train", loss.item(), "validation", v.item())
        if (step+1) % a.save_every == 0 or step+1 == a.steps:
            save(step+1)

if __name__ == "__main__":
    main()
