"""Leçon 04 : attention causale, sans dépendance."""
import math


def softmax(scores):
    if not scores or not all(math.isfinite(s) for s in scores):
        raise ValueError("Scores finis et non vides requis")
    maximum = max(scores)
    weights = [math.exp(s - maximum) for s in scores]
    total = sum(weights)
    return [w / total for w in weights]


def attention(queries, keys, values):
    """Chaque position ne consulte que son préfixe, elle-même incluse."""
    if not queries or len(queries) != len(keys) or len(keys) != len(values):
        raise ValueError("Séquences non vides et de même longueur requises")
    d = len(queries[0])
    v = len(values[0])
    if not d or not v or any(len(x) != d for x in queries + keys) or any(len(x) != v for x in values):
        raise ValueError("Dimensions incompatibles")
    outputs, weights = [], []
    for i, q in enumerate(queries):
        scores = [sum(a*b for a, b in zip(q, k)) / math.sqrt(d)
                  for k in keys[:i+1]]
        p = softmax(scores)
        outputs.append([sum(w * val[j] for w, val in zip(p, values))
                        for j in range(v)])
        weights.append(p + [0.0] * (len(keys)-i-1))
    return outputs, weights


def main():
    tokens = ["Camille", "aime", "les", "fleurs"]
    vectors = [[1., 0.], [0., 1.], [0.5, 0.5], [1., 0.]]
    outputs, weights = attention(vectors, vectors, vectors)
    print("Colonnes :", tokens)
    for token, row, output in zip(tokens, weights, outputs):
        print(token, [round(x, 3) for x in row], "->", output)


if __name__ == "__main__":
    main()
