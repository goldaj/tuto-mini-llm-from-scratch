"""Catalogue pédagogique : aucune promesse de qualité ni de compatibilité matérielle."""
from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class Candidate:
    repo: str
    billions: float
    architecture: str
    license: str = "Apache-2.0"

CANDIDATES = (
    Candidate("Qwen/Qwen3-1.7B", 1.7, "qwen3"),
    Candidate("HuggingFaceTB/SmolLM3-3B", 3.0, "smollm3"),
    Candidate("Qwen/Qwen3-4B-Instruct-2507", 4.0, "qwen3"),
)

def estimates(bits=4):
    if bits not in (4, 8, 16, 32):
        raise ValueError("Précision parmi 4, 8, 16 et 32 bits")
    return [dict(asdict(c), bits=bits, raw_weights_gb=round(c.billions * bits / 8, 3))
            for c in CANDIDATES]
