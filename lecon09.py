"""Auditer un petit corpus JSONL : provenance, licences, partitions."""
import argparse
import json
from mini_llm.corpus import load, split, check_overlap, normalized, shingles, summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus")
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--audit-overlap",action="store_true")
    args = parser.parse_args()
    groups = split(load(args.corpus), args.seed)
    if args.audit_overlap:
        check_overlap(groups)
    print(json.dumps({"partitions": summary(groups), "rights_verified": False,
                      "near_overlap_checked": args.audit_overlap}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
