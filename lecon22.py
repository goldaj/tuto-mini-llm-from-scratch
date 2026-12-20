"""Comparer le même modèle avec et sans adaptation, puis analyser les notes."""
import argparse
import json
from pathlib import Path
from pretrained_llm.comparison import evaluate,write_evaluation
from pretrained_llm.persona import DEFAULT_PROFILE,load_profile,system_prompt
from pretrained_llm.assessment import paired_report
from pretrained_llm.artifacts import MANIFEST,sha256
from mini_llm.evaluation import jsonl

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    gen=sub.add_parser("generate")
    gen.add_argument("base")
    gen.add_argument("adapter")
    gen.add_argument("--prompts",default="examples/evaluation_scenarios.jsonl")
    gen.add_argument("--profile",default=DEFAULT_PROFILE)
    gen.add_argument("--max-tokens",type=int,default=64)
    gen.add_argument("--output",required=True)
    s=sub.add_parser("score")
    s.add_argument("ratings")
    s.add_argument("key")
    a=p.parse_args()
    if a.action=="score":
        report=paired_report(jsonl(a.ratings),json.loads(Path(a.key).read_text(encoding="utf-8")),"base","adapted")
        print(json.dumps(report,ensure_ascii=False,indent=2))
    else:
        from pretrained_llm.hf_backend import HFBackend
        from pretrained_llm.adaptation import load_adapted,ADAPTER_MANIFEST
        def candidates():
            yield "base",sha256(Path(a.base)/MANIFEST),HFBackend(a.base)
            model,tok=load_adapted(a.base,a.adapter)
            yield "adapted",sha256(Path(a.adapter)/ADAPTER_MANIFEST),HFBackend(model=model,tokenizer=tok)
        rows,key=evaluate(jsonl(a.prompts),candidates(),a.max_tokens,system=system_prompt(load_profile(a.profile)))
        write_evaluation(a.output,rows,key)
        print(f"{len(rows)} réponses non notées")

if __name__=="__main__":
    main()
