"""Préparer une évaluation humaine à l'aveugle."""
import argparse
import json
import random
import torch
from mini_llm.checkpoint import load_model
from mini_llm.generation import generate_ids

def main():
    p=argparse.ArgumentParser()
    p.add_argument("prompts")
    p.add_argument("checkpoints",nargs="+")
    p.add_argument("--output",default="evaluation.jsonl")
    a=p.parse_args()
    models=[load_model(path)[:2] for path in a.checkpoints]
    rng=random.Random(7)
    with open(a.prompts,encoding="utf-8") as f:
        prompts=[json.loads(line) for line in f]
    key=[]
    with open(a.output,"w",encoding="utf-8") as f:
        for i,row in enumerate(prompts):
            candidates=list(enumerate(models))
            rng.shuffle(candidates)
            for j,(idx,(m,tok)) in enumerate(candidates):
                label=f"{i}-{j}"
                torch.manual_seed(7+i)
                result=generate_ids(m,tok,tok.prompt(row["user"]),64)
                f.write(json.dumps(dict(id=label,user=row["user"],answer=result,pertinence=None,fluidite=None,coherence=None,style=None),ensure_ascii=False)+"\n")
                key.append(dict(id=label,checkpoint=a.checkpoints[idx]))
    with open(a.output+".key.json","w",encoding="utf-8") as f:
        json.dump(key,f)

if __name__ == "__main__":
    main()
