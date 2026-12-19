"""Chat local avec historique borné et échantillonnage."""
import argparse
import sys
from mini_llm.checkpoint import load_model
from mini_llm.generation import generate, generate_ids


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
