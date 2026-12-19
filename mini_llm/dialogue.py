"""Affinage supervisé, indépendant du terminal."""
import json
import random
import torch
from torch.nn import functional as F
from .tokenizer import BPE
from .checkpoint import load_model, save_checkpoint

from .conversation import supervised_tokens

def example(tok: BPE, user: str, answer: str, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    return dialogue_example(tok, {"user":user,"assistant":answer}, context)

def dialogue_example(tok: BPE, row: dict, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids, labels = supervised_tokens(tok,row,context)
    return torch.tensor([ids]),torch.tensor([labels])

def fine_tune(checkpoint: str, dialogues: str, epochs: int = 3, output: str = "jade_mini.pt") -> None:
    m,tok,ck=load_model(checkpoint)
    if epochs <= 0:
        raise ValueError("Nombre d’époques positif requis")
    torch.manual_seed(7)
    m.train()
    opt=torch.optim.AdamW(m.parameters(),lr=0.0001)
    with open(dialogues,encoding="utf-8") as f:
        rows=[json.loads(line) for line in f]
    if not rows:
        raise ValueError("Corpus de dialogues vide")
    rng = random.Random(7)
    for epoch in range(epochs):
        rng.shuffle(rows)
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
        print("Epoch",epoch+1)
    ck = {k: ck[k] for k in ("format_version", "config", "pairs", "seed")}
    ck["stage"] = "dialogue"
    ck["weights"]=m.state_dict()
    ck["dialogue_epochs"]=epochs
    save_checkpoint(ck, output)
