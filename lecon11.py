"""Affinage supervisé : la perte porte uniquement sur la réponse."""
import argparse
import json
from pathlib import Path
import os
import random
import torch
from torch.nn import functional as F
from lecon06 import Model
from lecon07 import BPE

def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format_version") != 3:
        raise ValueError("Version de checkpoint non prise en charge")
    m = Model(**ck["config"])
    m.load_state_dict(ck["weights"])
    return m, BPE(ck["pairs"]), ck

def example(tok, user, answer, context):
    prefix = tok.prompt(user)
    response = tok.encode(answer)+[tok.end_token]
    ids = prefix+response
    if len(ids) > context+1 or not prefix or not response:
        raise ValueError("Dialogue trop long ou vide")
    labels = [-100]*(len(prefix)-1)+response
    return torch.tensor([ids[:-1]]), torch.tensor([labels])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("dialogues")
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--output",default="jade_mini.pt")
    a=p.parse_args()
    m,tok,ck=load_model(a.checkpoint)
    if a.epochs <= 0:
        p.error("Nombre d’époques positif requis")
    torch.manual_seed(7)
    m.train()
    opt=torch.optim.AdamW(m.parameters(),lr=0.0001)
    with open(a.dialogues,encoding="utf-8") as f:
        rows=[json.loads(line) for line in f]
    if not rows:
        p.error("Corpus de dialogues vide")
    rng = random.Random(7)
    for epoch in range(a.epochs):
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
    ck["dialogue_epochs"]=a.epochs
    target = Path(a.output)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(ck, temporary)
    os.replace(temporary, target)

if __name__ == "__main__":
    main()
