"""Préparer une évaluation humaine à l'aveugle."""
import argparse
import json
from pathlib import Path
import random
import torch
from mini_llm.checkpoint import load_model
from mini_llm.dialogue import file_digest
from mini_llm.generation import generate_ids
from mini_llm.evaluation import validate_prompts, jsonl, diagnostics, prompt_ids, response_digest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("prompts")
    p.add_argument("checkpoints",nargs="+")
    p.add_argument("--output",default="evaluation.jsonl")
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--max-tokens",type=int,default=64)
    a=p.parse_args()
    paths = [Path(path).resolve() for path in a.checkpoints]
    if a.max_tokens<=0 or len(paths)<2 or len(set(paths))!=len(paths):
        p.error("Tokens positifs et au moins deux checkpoints distincts requis")
    output, key_path = Path(a.output), Path(a.output+".key.json")
    if output.exists() or key_path.exists():
        p.error("Choisir un nouveau fichier de sortie et une nouvelle clé")
    hashes = [file_digest(path) for path in paths]
    if len(set(hashes)) != len(hashes):
        p.error("Les checkpoints doivent avoir des contenus distincts")
    models=[load_model(path)[:2] for path in paths]
    rng=random.Random(a.seed)
    prompts=validate_prompts(jsonl(a.prompts))
    # Vérifier la faisabilité pour tous les candidats avant toute génération.
    prepared=[[prompt_ids(tok,row,m.context) for m,tok in models] for row in prompts]
    key, responses = [], []
    for i,row in enumerate(prompts):
        candidates=list(enumerate(models))
        rng.shuffle(candidates)
        for j,(idx,(m,tok)) in enumerate(candidates):
            label=f"{i}-{j}"
            torch.manual_seed(a.seed+i)
            result=generate_ids(m,tok,prepared[i][idx],a.max_tokens)
            response=dict(id=label,user=row["user"],history=row.get("history",[]),
                          answer=result, diagnostics=diagnostics(result),
                          pertinence=None,fluidite=None,coherence=None,style=None)
            responses.append(response)
            key.append(dict(id=label,checkpoint=a.checkpoints[idx],scenario=row["id"],
                            family=row["family"],checkpoint_sha256=hashes[idx],digest=response_digest(response)))
    with output.open("x",encoding="utf-8") as f:
        for response in responses:
            f.write(json.dumps(response,ensure_ascii=False)+"\n")
    with key_path.open("x",encoding="utf-8") as f:
        json.dump(key,f,ensure_ascii=False)

if __name__ == "__main__":
    main()
