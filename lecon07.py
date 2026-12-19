"""BPE sur octets : apprentissage déterministe, français et Unicode."""
from mini_llm.tokenizer import BPE, merge

if __name__ == "__main__":
    t = BPE().fit(["Bonjour Jade ! Bonjour à toi !"])
    print(t.encode("Bonjour Jade !"), t.decode(t.encode("Bonjour Jade !")))
