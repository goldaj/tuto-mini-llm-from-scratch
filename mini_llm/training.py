"""Préentraînement indépendant du terminal."""
from dataclasses import dataclass
import random
from pathlib import Path
import hashlib
import torch
from mini_llm.model import Model
from mini_llm.checkpoint import save_checkpoint
from mini_llm.tokenizer import BPE
from mini_llm.batching import batch, device, loss_for
from mini_llm.corpus import load, split, check_overlap

@dataclass(frozen=True)
class TrainingConfig:
    corpus: str
    steps: int = 100
    context: int = 32
    dim: int = 64
    layers: int = 2
    heads: int = 4
    output: str = "mini_llm.pt"
    seed: int = 7
    resume: str | None = None
    token_store: Path | None = None
    audit_overlap: bool = False
    precision: str = "fp32"
    save_every: int = 20

def train(a: TrainingConfig) -> None:
    if a.precision not in ("fp32", "bf16"):
        raise ValueError("Précision invalide")
    if min(a.steps, a.context, a.dim, a.layers, a.heads, a.save_every) <= 0 or a.dim % a.heads:
        raise ValueError("Les paramètres numériques doivent être positifs")
    if a.precision == "bf16" and (device() != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 nécessite un GPU CUDA compatible")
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
        from mini_llm.token_store import WindowStore, write_store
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
            raise ValueError("Checkpoint incompatible avec cette expérience")
        m.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        rng.setstate(ck["python_rng"])
        torch.set_rng_state(ck["torch_rng"])
        if device() == "cuda":
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start = ck["steps"]
    if start >= a.steps:
        raise ValueError("--steps doit dépasser le nombre de pas déjà effectués")

    def save(step):
        save_checkpoint(dict(format_version=3, stage="pretrain", config=cfg,
                        pairs=tok.pairs, weights=m.state_dict(), seed=a.seed,
                        steps=step, optimizer=opt.state_dict(), fingerprint=fingerprint,
                        manifest=manifest, device=device(), precision=a.precision, python_rng=rng.getstate(),
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device()=="cuda" else []),
                   a.output)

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
