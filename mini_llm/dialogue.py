"""Affinage supervisé, indépendant du terminal."""
import json
import random
import torch
from torch.nn import functional as F
from .tokenizer import BPE
from .checkpoint import load_model, save_checkpoint

def example(tok: BPE, user: str, answer: str, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    prefix = tok.prompt(user)
    response = tok.encode(answer)+[tok.end_token]
    ids = prefix+response
    if len(ids) > context+1 or not prefix or not response:
        raise ValueError("Dialogue trop long ou vide")
    labels = [-100]*(len(prefix)-1)+response
    return torch.tensor([ids[:-1]]), torch.tensor([labels])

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
            x,y=example(tok,row["user"],row["assistant"],m.context)
            opt.zero_grad()
            logits=m(x)
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
            loss.backward()
            opt.step()
        print("Epoch",epoch+1)
    ck = {k: ck[k] for k in ("format_version", "config", "pairs", "seed")}
    ck["stage"] = "dialogue"
    ck["weights"]=m.state_dict()
    ck["dialogue_epochs"]=epochs
    save_checkpoint(ck, output)
