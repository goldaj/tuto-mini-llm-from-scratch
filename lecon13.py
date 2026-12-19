"""Chat local avec historique borné et échantillonnage."""
import argparse
import torch
from lecon11 import load_model

@torch.no_grad()
def generate(model,tok,prompt,max_tokens=64,temperature=0.8):
    if temperature <= 0:
        raise ValueError("Température positive requise")
    model.eval()
    ids=tok.encode(prompt)
    if not ids:
        raise ValueError("Prompt vide")
    output=[]
    for _ in range(max_tokens):
        x=torch.tensor([ids[-model.context:]])
        logits=model(x)[0,-1]/temperature
        token=torch.multinomial(logits.softmax(-1),1).item()
        ids.append(token)
        output.append(token)
        text=tok.decode(output)
        if "\n" in text:
            return text.split("\n",1)[0]
    return tok.decode(output)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint")
    a=p.parse_args()
    m,tok,_=load_model(a.checkpoint)
    history=""
    while True:
        user=input("Vous : ")
        if user=="/quit":
            break
        if user=="/reset":
            history=""
            continue
        prompt=history+"Utilisateur: "+user+"\nAssistant: "
        answer=generate(m,tok,prompt)
        print("Jade mini :",answer)
        history=tok.decode(tok.encode(prompt+answer+"\n")[-m.context:])

if __name__ == "__main__":
    main()
