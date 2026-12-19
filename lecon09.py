"""Corpus JSONL : id, text, license, source, family."""
from mini_llm.corpus import load, split, check_overlap, normalized, shingles

if __name__ == "__main__":
    import sys
    print([len(x) for x in split(load(sys.argv[1]))])
