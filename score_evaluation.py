"""Calculer les scores humains après notation à l'aveugle."""
import argparse
import json
from mini_llm.evaluation import score_files

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ratings")
    p.add_argument("key")
    args=p.parse_args()
    try:
        print(json.dumps(score_files(args.ratings,args.key),ensure_ascii=False,indent=2))
    except ValueError as exc:
        p.error(str(exc))
