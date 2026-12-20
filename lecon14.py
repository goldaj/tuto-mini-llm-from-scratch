"""Comprendre les poids ouverts et estimer leur taille théorique."""
import argparse
import json
from pretrained_llm.catalog import estimates

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bits", type=int, choices=[4,8,16,32], default=4)
    a = p.parse_args()
    print(json.dumps({"estimates": estimates(a.bits),
                      "warning": "Taille brute des poids, hors tokenizer, cache KV, activations et surcoûts."},
                     ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
