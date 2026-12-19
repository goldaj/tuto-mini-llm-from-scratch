"""Corpus JSONL : id, text, license, source, family."""
import json
import hashlib
import random

def load(path):
    docs, seen, ids = [], set(), set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if not all(isinstance(d.get(k), str) and d[k].strip() for k in ("id","text","license","source","family")):
                raise ValueError("Métadonnées manquantes")
            if d["id"] in ids:
                raise ValueError("Identifiant de document dupliqué")
            ids.add(d["id"])
            digest = hashlib.sha256(" ".join(d["text"].split()).casefold().encode()).hexdigest()
            if digest not in seen:
                docs.append(d)
                seen.add(digest)
    return docs

def split(docs, seed=7):
    families = sorted({d["family"] for d in docs})
    if len(families) < 3:
        raise ValueError("Au moins trois familles")
    random.Random(seed).shuffle(families)
    n = max(1, len(families)//10)
    val, test = set(families[:n]), set(families[n:2*n])
    return ([d for d in docs if d["family"] not in val|test],
            [d for d in docs if d["family"] in val],
            [d for d in docs if d["family"] in test])

if __name__ == "__main__":
    import sys
    print([len(x) for x in split(load(sys.argv[1]))])
