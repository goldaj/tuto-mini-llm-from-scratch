"""Propositions de corpus et compilation après relecture explicite."""
import json
from pathlib import Path
from mini_llm.evaluation import normalized,validate_prompts
from .persona import conversation

def separate(prompts,heldout):
    prompts=validate_prompts(prompts)
    heldout=validate_prompts(heldout)
    users={normalized(row["user"]) for row in heldout}
    families={row["family"] for row in heldout}
    if any(normalized(row["user"]) in users or row["family"] in families for row in prompts):
        raise ValueError("Recouvrement train/test : reformuler et séparer les familles")
    return prompts

def propose(prompts,heldout,backend,profile,source,max_tokens=96):
    rows=[]
    for row in separate(prompts,heldout):
        answer=backend.reply(conversation(profile,row["user"],row.get("history",[])),max_tokens)
        if not isinstance(answer,str): raise ValueError("Réponse non textuelle")
        rows.append(dict(id=row["id"],family=row["family"],user=row["user"],history=row.get("history",[]),
                         assistant=answer,source=source,approved=False,reviewer_note=""))
    return rows

def compile_reviewed(rows,heldout):
    rows=separate(rows,heldout)
    accepted=[]
    for row in rows:
        if row.get("approved") is not True:
            continue
        if not all(isinstance(row.get(k),str) and row[k].strip() for k in ("assistant","source","reviewer_note")):
            raise ValueError("Réponse, provenance et note de relecture requises")
        accepted.append({k:row[k] for k in ("id","family","user","assistant","source","reviewer_note")}|{"history":row.get("history",[])})
    if not accepted: raise ValueError("Aucune proposition approuvée")
    return accepted

def write_jsonl(path,rows):
    with Path(path).open("x",encoding="utf-8") as file:
        for row in rows: file.write(json.dumps(row,ensure_ascii=False)+"\n")
