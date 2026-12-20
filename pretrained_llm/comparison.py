"""Comparer des backends sans transformer des diagnostics en notes humaines."""
import json
from pathlib import Path
import random
from mini_llm.evaluation import CRITERIA, diagnostics, response_digest, validate_prompts

def evaluate(prompts, candidates, max_tokens=64, seed=7, system=None):
    """candidates: itérateur (nom, empreinte, backend) ; un modèle chargé à la fois."""
    prompts=validate_prompts(prompts)
    if max_tokens<1:
        raise ValueError("Budget positif requis")
    collected=[[] for _ in prompts]
    names, fingerprints=set(),set()
    for name,fingerprint,backend in candidates:
        if not name or not fingerprint or name in names or fingerprint in fingerprints:
            raise ValueError("Candidats distincts requis")
        names.add(name); fingerprints.add(fingerprint)
        for i,row in enumerate(prompts):
            messages=([{"role":"system","content":system}] if system else [])+row.get("history",[])+[{"role":"user","content":row["user"]}]
            answer=backend.reply(messages,max_tokens)
            if not isinstance(answer,str): raise ValueError("Réponse textuelle requise")
            collected[i].append((name,fingerprint,answer))
        del backend
    if len(names)<2: raise ValueError("Deux candidats requis")
    rng=random.Random(seed)
    rows,key=[],[]
    for i,(prompt,options) in enumerate(zip(prompts,collected)):
        rng.shuffle(options)
        for j,(name,fingerprint,answer) in enumerate(options):
            ident=f"{i}-{j}"
            row=dict(id=ident,user=prompt["user"],history=prompt.get("history",[]),answer=answer,
                     diagnostics=diagnostics(answer),**dict.fromkeys(CRITERIA))
            # Conserver le même prompt système explicite dans chaque ligne évaluée.
            if system:
                row["history"]=[{"role":"system","content":system}]+row["history"]
            rows.append(row)
            key.append(dict(id=ident,checkpoint=name,scenario=prompt["id"],family=prompt["family"],
                            checkpoint_sha256=fingerprint,digest=response_digest(row)))
    return rows,key

def write_evaluation(output,rows,key):
    path=Path(output)
    secret=Path(str(path)+".key.json")
    if path.exists() or secret.exists():
        raise ValueError("Choisir une nouvelle destination")
    with path.open("x",encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False)+"\n")
    try:
        with secret.open("x",encoding="utf-8") as stream:
            json.dump(key,stream,ensure_ascii=False,indent=2)
    except Exception:
        path.unlink()
        raise
