"""Préentraînement indépendant du terminal."""
from dataclasses import dataclass
import random
from pathlib import Path
import hashlib
import json
import math
import time
import torch
from mini_llm.model import Model
from mini_llm.checkpoint import save_checkpoint
from mini_llm.tokenizer import BPE
from mini_llm.batching import batch, resolve_device, loss_for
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
    batch_size: int = 4
    learning_rate: float = 0.001
    metrics: Path | None = None
    target: str = "auto"

def train(a: TrainingConfig) -> None:
    if a.precision not in ("fp32", "bf16"):
        raise ValueError("Précision invalide")
    if min(a.steps, a.context, a.dim, a.layers, a.heads, a.save_every, a.batch_size) <= 0 or a.dim % a.heads:
        raise ValueError("Les paramètres numériques doivent être positifs")
    if not math.isfinite(a.learning_rate) or a.learning_rate <= 0:
        raise ValueError("Taux d'apprentissage positif et fini requis")
    output = Path(a.output).resolve()
    inputs = {Path(a.corpus).resolve()}
    if a.resume:
        inputs.add(Path(a.resume).resolve())
    metrics = Path(a.metrics).resolve() if a.metrics else None
    if output == Path(a.corpus).resolve() or (metrics and metrics in inputs | {output}):
        raise ValueError("Les fichiers d’entrée, de métriques et de sortie doivent être distincts")
    if output.exists() and (not a.resume or output != Path(a.resume).resolve()):
        raise ValueError("Checkpoint de sortie existant : choisir un autre nom ou reprendre ce checkpoint")
    if metrics and metrics.exists():
        raise ValueError("Journal de métriques existant : choisir un autre nom")
    if a.token_store:
        store = Path(a.token_store).resolve()
        if output.is_relative_to(store) or (metrics and metrics.is_relative_to(store)):
            raise ValueError("Les sorties doivent rester hors du dossier de stockage tokenisé")
    target = resolve_device(a.target)
    if a.precision == "bf16" and (target != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 nécessite un GPU CUDA compatible")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    with open(a.corpus, "rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        fingerprint = digest.hexdigest()
    if a.token_store:
        if a.audit_overlap:
            raise ValueError("Audit de similarité exhaustif réservé au mode mémoire")
        from mini_llm.disk_corpus import prepare
        tok, tr, va, manifest = prepare(a.corpus, a.token_store, a.context, a.seed)
    else:
        train,val,test = split(load(a.corpus), a.seed)
        if a.audit_overlap:
            check_overlap((train,val,test))
        manifest = [[d["id"] for d in group] for group in (train,val,test)]
        tok = BPE().fit([d["text"] for d in train])
        tr,va = [[tok.encode(d["text"]) for d in ds] for ds in (train,val)]
        for label, docs in (("train", tr), ("validation", va)):
            if not any(len(doc) > a.context for doc in docs):
                raise ValueError(f"Aucune fenêtre de {label} : réduire --context ou enrichir le corpus")
    cfg = dict(vocab=tok.model_vocab, context=a.context, dim=a.dim, layers=a.layers, heads=a.heads)
    m = Model(**cfg).to(target)
    opt = torch.optim.AdamW(m.parameters(), lr=a.learning_rate)
    start = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=True)
        if (ck.get("stage") != "pretrain" or ck.get("format_version") != 3
                or ck.get("config") != cfg or ck.get("fingerprint") != fingerprint
                or ck.get("precision", "fp32") != a.precision
                or ck.get("batch_size", 4) != a.batch_size
                or ck.get("learning_rate", 0.001) != a.learning_rate
                or ck.get("seed") != a.seed or ck.get("manifest") != manifest
                or ck.get("pairs") != tok.pairs or ck.get("device") != target):
            raise ValueError("Checkpoint incompatible avec cette expérience")
        m.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        rng.setstate(ck["python_rng"])
        torch.set_rng_state(ck["torch_rng"])
        if target == "cuda":
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start = ck["steps"]
    if start >= a.steps:
        raise ValueError("--steps doit dépasser le nombre de pas déjà effectués")

    def save(step):
        save_checkpoint(dict(format_version=3, stage="pretrain", config=cfg,
                        pairs=tok.pairs, weights=m.state_dict(), seed=a.seed,
                        steps=step, batch_size=a.batch_size, learning_rate=a.learning_rate, optimizer=opt.state_dict(), fingerprint=fingerprint,
                        manifest=manifest, device=target, precision=a.precision, python_rng=rng.getstate(),
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if target=="cuda" else []),
                   a.output)

    if a.metrics:
        with metrics.open("x", encoding="utf-8") as log:
            log.write(json.dumps(dict(event="config", model=cfg, seed=a.seed,
                batch_size=a.batch_size, learning_rate=a.learning_rate, fingerprint=fingerprint,
                manifest=manifest, precision=a.precision, device=target, start=start))+"\n")

    if target == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for step in range(start, a.steps):
        m.train()
        opt.zero_grad()
        with torch.autocast(device_type=target, dtype=torch.bfloat16, enabled=a.precision=="bf16"):
            loss = loss_for(m,*batch(tr,a.context,a.batch_size,rng,target))
        if not torch.isfinite(loss):
            raise FloatingPointError("Perte non finie : entraînement interrompu")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1., error_if_nonfinite=True)
        opt.step()
        if step % 20 == 0 or step == a.steps-1:
            m.eval()
            with torch.no_grad():
                v = loss_for(m,*batch(va,a.context,a.batch_size,random.Random(42),target))
            if not torch.isfinite(v):
                raise FloatingPointError("Validation non finie")
            print(step+1, "train", loss.item(), "validation", v.item())
            if a.metrics:
                with metrics.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(dict(event="metrics", step=step+1, train_loss=loss.item(),
                        validation_loss=v.item(), validation_perplexity=math.exp(v.item()) if v.item() <= 700 else None,
                        tokens_seen=(step+1)*a.batch_size*a.context), allow_nan=False)+"\n")
        if (step+1) % a.save_every == 0 or step+1 == a.steps:
            save(step+1)
    if target == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    result = dict(event="performance", elapsed_seconds=elapsed,
                  tokens_per_second=(a.steps-start)*a.batch_size*a.context/max(elapsed, 1e-9),
                  cuda_peak_bytes=torch.cuda.max_memory_allocated() if target=="cuda" else None)
    print(json.dumps(result))
    if a.metrics:
        with metrics.open("a", encoding="utf-8") as log:
            log.write(json.dumps(result)+"\n")
