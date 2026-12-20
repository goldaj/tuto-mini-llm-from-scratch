"""Définir et essayer une personnalité sans toucher aux poids."""
import argparse
import json
from pretrained_llm.persona import DEFAULT_PROFILE,load_profile,conversation

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",default=DEFAULT_PROFILE)
    p.add_argument("--message",default="Bonjour Assistant !")
    p.add_argument("--model",help="Modèle local facultatif ; sinon afficher les messages")
    p.add_argument("--max-tokens",type=int,default=64)
    a=p.parse_args()
    messages=conversation(load_profile(a.profile),a.message)
    if a.model:
        from pretrained_llm.hf_backend import HFBackend
        print(HFBackend(a.model).reply(messages,a.max_tokens))
    else:
        print(json.dumps(messages,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
