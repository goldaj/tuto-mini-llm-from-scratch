"""Evaluation aveugle : diagnostic automatique distinct de la note humaine."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import unicodedata
from .conversation import messages

CRITERIA=("pertinence","fluidite","coherence","style")
MIN_SCENARIOS=100
PASS_MEAN=1.5

def jsonl(path):
    with open(path,encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def validate_prompts(rows):
    seen, ids = set(), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Scénario invalide")
        for field in ("id", "family", "user"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Champ de scénario invalide : {field}")
        history = row.get("history", [])
        if not isinstance(history, list):
            raise ValueError("Historique invalide")
        if history:
            messages({"messages": history})
        identity = (tuple(normalized(turn["content"]) for turn in history), normalized(row["user"]))
        if row["id"] in ids or identity in seen:
            raise ValueError("Scénario ou prompt dupliqué")
        ids.add(row["id"])
        seen.add(identity)
    if not rows:
        raise ValueError("Aucun scénario")
    return rows

def prompt_ids(tok, row, context):
    """Le test contrôle tout l'historique fourni, sans troncature silencieuse."""
    ids = []
    for user, assistant in zip(row.get("history", [])[::2], row.get("history", [])[1::2]):
        ids.extend(tok.prompt(user["content"]) + tok.encode(assistant["content"]) + [tok.end_token])
    ids.extend(tok.prompt(row["user"]))
    if len(ids) > context:
        raise ValueError(f"Scénario {row['id']} trop long pour le contexte {context}")
    return ids

def response_digest(row):
    """Lier texte et historique à une réponse avant la notation (pas une signature)."""
    if not isinstance(row, dict) or any(not isinstance(row.get(k),str) for k in ("id", "user", "answer")):
        raise ValueError("Réponse incomplète")
    fields = {k: row[k] for k in ("id", "user", "answer")}
    fields["history"] = row.get("history", [])
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

def diagnostics(answer):
    words=answer.split()
    return dict(empty=not bool(answer.strip()), replacement_chars=answer.count("\ufffd"),
                repeated_word_fraction=1-len(set(words))/len(words) if words else None)

def score(rows, key, min_scenarios=MIN_SCENARIOS):
    """Refuser notes manquantes, hors échelle, ou plan non apparié."""
    if min_scenarios<=0: raise ValueError("Minimum positif requis")
    if not isinstance(key, list) or not all(isinstance(item, dict) and
            all(isinstance(item.get(k), str) and item[k].strip()
                for k in ("id", "checkpoint", "scenario", "family", "digest")) for item in key):
        raise ValueError("Clé d’évaluation invalide")
    keymap={item["id"]:item for item in key}
    if len(keymap)!=len(key) or not key or len(rows)!=len(key):
        raise ValueError("Clé ou taille invalide")
    grouped=defaultdict(list)
    by_scenario=defaultdict(set)
    seen=set()
    scenario_prompts = {}
    for row in rows:
        digest = response_digest(row)
        ident=row["id"]
        if ident in seen or ident not in keymap: raise ValueError("Identifiant invalide")
        seen.add(ident)
        item=keymap[ident]
        if item["digest"] != digest:
            raise ValueError("Réponse ou prompt modifié depuis la génération")
        ratings=[row.get(c) for c in CRITERIA]
        if any(type(x) is not int or not 0<=x<=2 for x in ratings):
            raise ValueError("Toutes les notes doivent être des entiers 0–2")
        model=item["checkpoint"]
        scenario=item["scenario"]
        prompt = (item["family"], row["user"], row.get("history", []))
        if scenario in scenario_prompts and scenario_prompts[scenario] != prompt:
            raise ValueError("Les candidats d’un même scénario doivent partager le même prompt et la même famille")
        scenario_prompts[scenario] = prompt
        if model in by_scenario[scenario]: raise ValueError("Candidat dupliqué")
        by_scenario[scenario].add(model)
        grouped[model].append(ratings)
    models=set(grouped)
    if len(models) < 2: raise ValueError("Deux candidats distincts requis pour la comparaison")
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
