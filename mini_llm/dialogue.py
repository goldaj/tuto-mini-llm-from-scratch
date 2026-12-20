"""Affinage supervisé, indépendant du terminal."""
import hashlib
import json
from pathlib import Path
import random
import torch
from torch.nn import functional as F
from .tokenizer import BPE
from .checkpoint import load_model, save_checkpoint

from .conversation import supervised_tokens

def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def example(tok: BPE, user: str, answer: str, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    return dialogue_example(tok, {"user":user,"assistant":answer}, context)

def dialogue_example(tok: BPE, row: dict, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids, labels = supervised_tokens(tok,row,context)
    return torch.tensor([ids]),torch.tensor([labels])

def fine_tune(checkpoint: str, dialogues: str, epochs: int = 3, output: str = "adapted_mini.pt", seed: int = 7) -> None:
    if Path(checkpoint).resolve() == Path(output).resolve() or Path(dialogues).resolve() == Path(output).resolve():
        raise ValueError("La sortie doit différer des entrées")
    if Path(output).exists():
        raise ValueError("Checkpoint de sortie existant : choisir un autre nom")
    m,tok,ck=load_model(checkpoint)
    if epochs <= 0:
        raise ValueError("Nombre d’époques positif requis")
    torch.manual_seed(seed)
    m.train()
    opt=torch.optim.AdamW(m.parameters(),lr=0.0001)
    with open(dialogues,encoding="utf-8") as f:
        rows=[json.loads(line) for line in f]
    if not rows:
        raise ValueError("Corpus de dialogues vide")
    # Refuser tout exemple invalide avant le premier pas.
    for row in rows:
        supervised_tokens(tok, row, m.context)
    rng = random.Random(seed)
    for epoch in range(epochs):
        rng.shuffle(rows)
        losses = []
        for row in rows:
            x,y=dialogue_example(tok,row,m.context)
            opt.zero_grad()
            logits=m(x)
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
            if not torch.isfinite(loss):
                raise FloatingPointError("Perte dialogue non finie")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        print("Epoch",epoch+1,"train_loss",sum(losses)/len(losses))
    provenance = dict(dialogue_seed=seed, dialogue_fingerprint=file_digest(dialogues),
                      parent_fingerprint=file_digest(checkpoint))
    ck = {k: ck[k] for k in ("format_version", "config", "pairs", "seed")}
    ck.update(provenance)
    ck["stage"] = "dialogue"
    ck["weights"]=m.state_dict()
    ck["dialogue_epochs"]=epochs
    save_checkpoint(ck, output)
