"""Corpus JSONL : id, text, license, source, family."""
from pathlib import Path
import json
import hashlib
import random
import unicodedata

def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def shingles(text: str) -> set:
    words = normalized(text).split()
    return {tuple(words[i:i+5]) for i in range(len(words)-4)}

def check_overlap(groups, threshold=0.8):
    """Contrôle exact de Jaccard pour petits corpus, coût quadratique."""
    if not 0 < threshold <= 1:
        raise ValueError("Seuil invalide")
    prepared = [[(d["id"], shingles(d["text"])) for d in group] for group in groups]
    for i, group in enumerate(prepared):
        for other in prepared[i+1:]:
            for a, x in group:
                for b, y in other:
                    if x and y and len(x & y) / len(x | y) >= threshold:
                        raise ValueError(f"Documents proches entre partitions : {a}, {b}")

def load(path: str | Path) -> list[dict[str, str]]:
    docs, seen, ids = [], set(), set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if not all(isinstance(d.get(k), str) and d[k].strip() for k in ("id","text","license","source","family")):
                raise ValueError("Métadonnées manquantes")
            if d["id"] in ids:
                raise ValueError("Identifiant de document dupliqué")
            ids.add(d["id"])
            digest = hashlib.sha256(normalized(d["text"]).encode()).hexdigest()
            if digest not in seen:
                docs.append(d)
                seen.add(digest)
    return docs

def split(docs: list[dict[str, str]], seed: int = 7) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    families = sorted({d["family"] for d in docs})
    if len(families) < 3:
        raise ValueError("Au moins trois familles")
    random.Random(seed).shuffle(families)
    n = max(1, len(families)//10)
    val, test = set(families[:n]), set(families[n:2*n])
    return ([d for d in docs if d["family"] not in val|test],
            [d for d in docs if d["family"] in val],
            [d for d in docs if d["family"] in test])

