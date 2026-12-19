"""Evaluation aveugle : diagnostic automatique distinct de la note humaine."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
import unicodedata

CRITERIA=("pertinence","fluidite","coherence","style")
MIN_SCENARIOS=100
PASS_MEAN=1.5

def jsonl(path):
    with open(path,encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def validate_prompts(rows):
    seen=set()
    for row in rows:
        prompt=row.get("user")
        if not isinstance(prompt,str) or not prompt.strip() or normalized(prompt) in seen:
            raise ValueError("Prompt vide ou dupliqué")
        seen.add(normalized(prompt))
    if not rows: raise ValueError("Aucun scénario")
    return rows

def diagnostics(answer):
    words=answer.split()
    return dict(empty=not bool(answer.strip()), replacement_chars=answer.count("\ufffd"),
                repeated_word_fraction=1-len(set(words))/len(words) if words else None)

def score(rows, key, min_scenarios=MIN_SCENARIOS):
    """Refuser notes manquantes, hors échelle, ou plan non apparié."""
    if min_scenarios<=0: raise ValueError("Minimum positif requis")
    keymap={item["id"]:item for item in key}
    if len(keymap)!=len(key) or not key or len(rows)!=len(key):
        raise ValueError("Clé ou taille invalide")
    grouped=defaultdict(list)
    by_scenario=defaultdict(set)
    seen=set()
    for row in rows:
        ident=row["id"]
        if ident in seen or ident not in keymap: raise ValueError("Identifiant invalide")
        seen.add(ident)
        item=keymap[ident]
        ratings=[row.get(c) for c in CRITERIA]
        if any(type(x) is not int or not 0<=x<=2 for x in ratings):
            raise ValueError("Toutes les notes doivent être des entiers 0–2")
        model=item["checkpoint"]
        scenario=item.get("scenario",ident.split("-")[0])
        if model in by_scenario[scenario]: raise ValueError("Candidat dupliqué")
        by_scenario[scenario].add(model)
        grouped[model].append(ratings)
    models=set(grouped)
    if any(v!=models for v in by_scenario.values()): raise ValueError("Plan non apparié")
    summary={}
    for model,ratings in grouped.items():
        means={c:statistics.mean(row[i] for row in ratings) for i,c in enumerate(CRITERIA)}
        summary[model]={"scenarios":len(ratings),"means":means,
            "threshold_met":len(ratings)>=min_scenarios and all(x>=PASS_MEAN for x in means.values())}
    return {"minimum_scenarios":min_scenarios,"threshold_per_criterion":PASS_MEAN,
            "human_scores":summary,"scenarios":len(by_scenario)}

def score_files(ratings,key):
    return score(jsonl(ratings),json.loads(Path(key).read_text(encoding="utf-8")))
