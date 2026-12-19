"""Chat local avec historique borné et échantillonnage."""
import argparse
import sys
from mini_llm.checkpoint import load_model
from mini_llm.generation import generate, generate_ids
from mini_llm.conversation import Conversation


def main():
    # Les sorties d’un modèle sur octets peuvent contenir tout Unicode.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint")
    a=p.parse_args()
    m,tok,_=load_model(a.checkpoint)
    session=Conversation(tok,m.context)
    while True:
        try:
            user=input("Vous : ")
        except (EOFError, KeyboardInterrupt):
            break
        if user=="/quit":
            break
        if user=="/reset":
            session.reset()
            continue
        try:
            prompt=session.prompt(user)
        except ValueError as exc:
            print(exc)
            continue
        output=generate_ids(m,tok,prompt,return_tokens=True)
        print("Jade mini :",tok.decode(output))
        session.remember(user,output)

if __name__ == "__main__":
    main()
