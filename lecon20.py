"""Former un adaptateur LoRA miniature, sans changer les poids de base."""
import argparse
import json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--seed",type=int,default=7)
    a=p.parse_args()
    from pretrained_llm.lora_manual import experiment
    print(json.dumps(experiment(a.steps,a.seed),indent=2))

if __name__=="__main__":
    main()
