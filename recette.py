"""Recette pédagogique isolée, sans modifier le dépôt ni utiliser de données privées."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent

def run(name, args, work, stdin=None):
    print(f"RECETTE {name}",flush=True)
    env=os.environ.copy()
    env["PYTHONUTF8"]="1"
    env.setdefault("OMP_NUM_THREADS","1")
    env.setdefault("MKL_NUM_THREADS","1")
    subprocess.run([sys.executable,*map(str,args)], cwd=work, input=stdin,
                   text=True, encoding="utf-8", env=env, check=True, timeout=180)

def acceptance(basic=False):
    with tempfile.TemporaryDirectory(prefix="mini-llm-recette-") as directory:
        work=Path(directory)
        run("01",[ROOT/"lecon01.py","--output",work/"modele_bigram.json"],work)
        run("02",[ROOT/"lecon02.py","--epochs","3","--length","10","--output",work/"softmax.json"],work)
        run("03",[ROOT/"lecon03.py","--epochs","3","--length","10","--output",work/"mlp.json"],work)
        run("04",[ROOT/"lecon04.py"],work)
        for file in ("modele_bigram.json","softmax.json","mlp.json"):
            json.loads((work/file).read_text(encoding="utf-8"))
        if basic:
            print("RECETTE BASE OK",flush=True)
            return
        for num in range(5,9):
            run(f"{num:02}",[ROOT/f"lecon{num:02}.py"],work)
        corpus=ROOT/"examples/corpus_demo.jsonl"
        run("09",[ROOT/"lecon09.py",corpus],work)
        common=[ROOT/"lecon10.py",corpus,"--context","128","--dim","16","--layers","1","--target","cpu"]
        run("10 train",common+["--steps","2","--metrics","metrics.jsonl"],work)
        run("10 resume",common+["--steps","3","--resume","mini_llm.pt","--metrics","resume.jsonl"],work)
        run("10 disk",common+["--steps","2","--token-store","disk","--output","disk.pt"],work)
        run("11",[ROOT/"lecon11.py","mini_llm.pt",ROOT/"examples/dialogues_demo.jsonl","--epochs","1"],work)
        run("12",[ROOT/"lecon12.py",ROOT/"examples/evaluation_scenarios.jsonl","mini_llm.pt","adapted_mini.pt",
                  "--max-tokens","4","--output","evaluation.jsonl"],work)
        run("13",[ROOT/"lecon13.py","adapted_mini.pt"],work,stdin="Bonjour\n/reset\nSalut\n/quit\n")
        run("benchmark",[ROOT/"benchmark_inference.py","adapted_mini.pt","--tokens","8","--repeats","2"],work)
        for name in ("mini_llm.pt","disk.pt","adapted_mini.pt"):
            if not (work/name).stat().st_size: raise RuntimeError(f"Checkpoint vide : {name}")
        rows=[json.loads(line) for line in (work/"evaluation.jsonl").read_text(encoding="utf-8").splitlines()]
        key=json.loads((work/"evaluation.jsonl.key.json").read_text(encoding="utf-8"))
        if len(rows)!=200 or set(r["id"] for r in rows)!=set(r["id"] for r in key):
            raise RuntimeError("Évaluation incomplète")
        from mini_llm.evaluation import CRITERIA, response_digest
        digests={r["id"]:r["digest"] for r in key}
        if any(response_digest(r)!=digests[r["id"]] for r in rows):
            raise RuntimeError("Réponse dissociée de la clé")
        if any(r[c] is not None for r in rows for c in CRITERIA):
            raise RuntimeError("Une note humaine a été inventée")
        print("RECETTE 13 LEÇONS OK (100 scénarios, 200 réponses non notées)",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--basic",action="store_true",help="Leçons 01 à 04 sans PyTorch")
    acceptance(p.parse_args().basic)
