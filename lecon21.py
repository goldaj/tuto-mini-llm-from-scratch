"""Appliquer LoRA au modèle choisi ; QLoRA optionnelle sur GPU."""
import argparse
import json
from pretrained_llm.persona import DEFAULT_PROFILE,load_profile
from pretrained_llm.adaptation import train_adapter

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("dialogues")
    p.add_argument("--output",required=True)
    p.add_argument("--steps",type=int,default=10)
    p.add_argument("--rank",type=int,default=4)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--max-length",type=int,default=512)
    p.add_argument("--target",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--qlora",action="store_true")
    p.add_argument("--profile",default=DEFAULT_PROFILE)
    p.add_argument("--heldout",default="examples/evaluation_scenarios.jsonl")
    a=p.parse_args()
    args=vars(a)
    args["profile"]=load_profile(args["profile"])
    print(json.dumps(train_adapter(**args),ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
