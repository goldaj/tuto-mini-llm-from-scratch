"""Chat local avec historique borné et échantillonnage."""
import argparse
import math
import sys
import torch
from lecon11 import load_model

@torch.no_grad()
def generate(model,tok,prompt,max_tokens=64,temperature=0.8):
    if not math.isfinite(temperature) or temperature <= 0 or max_tokens <= 0:
        raise ValueError("Température positive requise")
    model.eval()
    ids=tok.encode(prompt)
    return generate_ids(model, tok, ids, max_tokens, temperature)

@torch.no_grad()
def generate_ids(model, tok, ids, max_tokens=64, temperature=0.8, return_tokens=False, use_cache=True):
    if not math.isfinite(temperature) or temperature <= 0 or max_tokens <= 0:
        raise ValueError("Paramètres de génération invalides")
    model.eval()
    ids=list(ids)
    if not ids:
        raise ValueError("Prompt vide")
    output=[]
    caches = None
    target = next(model.parameters()).device
    for _ in range(max_tokens):
        if use_cache:
            # Positions absolues apprises : reconstruire après glissement.
            if caches is None or len(ids) > model.context:
                x = torch.tensor([ids[-model.context:]], device=target)
                scores, caches = model.with_cache(x)
            else:
                x = torch.tensor([[ids[-1]]], device=target)
                scores, caches = model.with_cache(x, caches)
        else:
            x = torch.tensor([ids[-model.context:]], device=target)
            scores = model(x)
        logits=scores[0,-1]/temperature
        logits[tok.user_token:tok.end_token] = float('-inf')
        token=torch.multinomial(logits.softmax(-1),1).item()
        if token == tok.end_token:
            break
        ids.append(token)
        output.append(token)
    return output if return_tokens else tok.decode(output)

def main():
    # Les sorties d’un modèle sur octets peuvent contenir tout Unicode.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint")
    a=p.parse_args()
    m,tok,_=load_model(a.checkpoint)
    history=[]
    while True:
        try:
            user=input("Vous : ")
        except (EOFError, KeyboardInterrupt):
            break
        if user=="/quit":
            break
        if user=="/reset":
            history=[]
            continue
        prompt=history+tok.prompt(user)
        output=generate_ids(m,tok,prompt,return_tokens=True)
        print("Jade mini :",tok.decode(output))
        history=(prompt+output+[tok.end_token])[-m.context:]

if __name__ == "__main__":
    main()
