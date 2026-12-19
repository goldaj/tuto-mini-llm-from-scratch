"""BPE sur octets : apprentissage déterministe, français et Unicode."""
from collections import Counter

def merge(ids, pair, token):
    out, i = [], 0
    while i < len(ids):
        if tuple(ids[i:i+2]) == pair:
            out.append(token)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

class BPE:
    def __init__(self, pairs=()):
        self.pairs = [tuple(p) for p in pairs]
        for i, pair in enumerate(self.pairs):
            if len(pair) != 2 or any(not isinstance(x, int) or not 0 <= x < 256+i for x in pair):
                raise ValueError("Fusion BPE invalide")
    @property
    def vocab(self):
        return 256 + len(self.pairs)
    @property
    def user_token(self):
        return self.vocab
    @property
    def assistant_token(self):
        return self.vocab + 1
    @property
    def end_token(self):
        return self.vocab + 2
    @property
    def model_vocab(self):
        return self.vocab + 3
    def prompt(self, user: str):
        return [self.user_token] + self.encode(user) + [self.assistant_token]
    def fit(self, texts, merges=64):
        if merges < 0:
            raise ValueError("Nombre de fusions négatif")
        self.pairs = []
        docs = [list(t.encode("utf-8")) for t in texts]
        for _ in range(merges):
            counts = Counter(p for d in docs for p in zip(d, d[1:]))
            if not counts:
                break
            pair = min(counts, key=lambda p: (-counts[p], p))
            if counts[pair] < 2:
                break
            token = self.vocab
            self.pairs.append(pair)
            docs = [merge(d, pair, token) for d in docs]
        return self
    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for i, pair in enumerate(self.pairs):
            ids = merge(ids, pair, 256+i)
        return ids
    def decode_bytes(self, ids):
        table = [bytes([i]) for i in range(256)]
        for a,b in self.pairs:
            table.append(table[a]+table[b])
        if any(not isinstance(i, int) or not 0 <= i < len(table) for i in ids):
            raise ValueError("Token hors vocabulaire")
        return b"".join(table[i] for i in ids)
    def decode(self, ids):
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

if __name__ == "__main__":
    t = BPE().fit(["Bonjour Jade ! Bonjour à toi !"])
    print(t.encode("Bonjour Jade !"), t.decode(t.encode("Bonjour Jade !")))
