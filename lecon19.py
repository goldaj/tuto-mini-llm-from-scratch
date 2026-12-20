"""Générer des propositions avec un professeur local et relire le corpus."""
import argparse
from pathlib import Path
from mini_llm.evaluation import jsonl
from pretrained_llm.teacher import propose,compile_reviewed,write_jsonl
from pretrained_llm.persona import DEFAULT_PROFILE,load_profile
from pretrained_llm.artifacts import MANIFEST,sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    gen=sub.add_parser("propose")
    gen.add_argument("prompts")
    gen.add_argument("teacher")
    gen.add_argument("--profile",default=DEFAULT_PROFILE)
    gen.add_argument("--max-tokens",type=int,default=96)
    compile=sub.add_parser("compile")
    compile.add_argument("reviewed")
    for action in (gen,compile):
        action.add_argument("--heldout",default="examples/evaluation_scenarios.jsonl")
        action.add_argument("--output",required=True)
    a=p.parse_args()
    heldout=jsonl(a.heldout)
    if a.action=="propose":
        from pretrained_llm.hf_backend import HFBackend
        rows=propose(jsonl(a.prompts),heldout,HFBackend(a.teacher),load_profile(a.profile),
                     sha256(Path(a.teacher)/MANIFEST),a.max_tokens)
    else:
        rows=compile_reviewed(jsonl(a.reviewed),heldout)
    write_jsonl(a.output,rows)
    print(f"{len(rows)} lignes ; action={a.action}")

if __name__=="__main__":
    main()
