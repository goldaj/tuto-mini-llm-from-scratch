"""Préparer une évaluation humaine à l'aveugle."""
import argparse
import json
import random
import torch
from mini_llm.checkpoint import load_model
from mini_llm.generation import generate_ids
from mini_llm.evaluation import validate_prompts, jsonl, diagnostics

def main():
    p=argparse.ArgumentParser()
    p.add_argument("prompts")
    p.add_argument("checkpoints",nargs="+")
    p.add_argument("--output",default="evaluation.jsonl")
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--max-tokens",type=int,default=64)
    a=p.parse_args()
    if a.max_tokens<=0 or len(set(a.checkpoints))!=len(a.checkpoints):
        p.error("Tokens positifs et checkpoints distincts requis")
    models=[load_model(path)[:2] for path in a.checkpoints]
    rng=random.Random(a.seed)
    prompts=validate_prompts(jsonl(a.prompts))
    key=[]
    with open(a.output,"w",encoding="utf-8") as f:
        for i,row in enumerate(prompts):
            candidates=list(enumerate(models))
            rng.shuffle(candidates)
            for j,(idx,(m,tok)) in enumerate(candidates):
                label=f"{i}-{j}"
                torch.manual_seed(a.seed+i)
                result=generate_ids(m,tok,tok.prompt(row["user"]),a.max_tokens)
                f.write(json.dumps(dict(id=label,user=row["user"],answer=result, diagnostics=diagnostics(result), pertinence=None,fluidite=None,coherence=None,style=None),ensure_ascii=False)+"\n")
                key.append(dict(id=label,checkpoint=a.checkpoints[idx],scenario=str(i),family=row.get("family",str(i))))
    with open(a.output+".key.json","w",encoding="utf-8") as f:
        json.dump(key,f)

if __name__ == "__main__":
    main()
