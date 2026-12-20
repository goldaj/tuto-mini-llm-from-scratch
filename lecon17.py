"""Comparer en aveugle au moins deux modèles locaux."""
import argparse
from pathlib import Path
from pretrained_llm.artifacts import MANIFEST, sha256
from pretrained_llm.comparison import evaluate, write_evaluation
from mini_llm.evaluation import jsonl

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompts")
    p.add_argument("models",nargs="+",help="nom=dossier-local")
    p.add_argument("--output",required=True)
    p.add_argument("--max-tokens",type=int,default=64)
    a=p.parse_args()
    pairs=[s.split("=",1) for s in a.models]
    if len(pairs)<2 or any(len(x)!=2 or not all(x) for x in pairs):
        p.error("Au moins deux candidats nom=dossier")
    def candidates():
        from pretrained_llm.hf_backend import HFBackend
        for name,path in pairs:
            yield name,sha256(Path(path)/MANIFEST),HFBackend(path)
    try:
        rows,key=evaluate(jsonl(a.prompts),candidates(),a.max_tokens)
        write_evaluation(a.output,rows,key)
        print(f"{len(rows)} réponses non notées")
    except (ValueError,OSError) as exc:
        p.error(str(exc))

if __name__=="__main__":
    main()
