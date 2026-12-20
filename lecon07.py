"""BPE sur octets : apprentissage déterministe, français et Unicode."""
import argparse
from mini_llm.tokenizer import BPE, merge

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--merges",type=int,default=64)
    p.add_argument("--text",default="Bonjour Assistant !")
    a = p.parse_args()
    t = BPE().fit(["Bonjour Assistant ! Bonjour à toi !"],merges=a.merges)
    print("Octets :", list(a.text.encode("utf-8")))
    print("Fusions :", t.pairs)
    print("Tokens :", t.encode(a.text), "| Décodage :", t.decode(t.encode(a.text)))
