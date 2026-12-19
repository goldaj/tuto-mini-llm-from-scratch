"""Leçon 10 : configurer et lancer un préentraînement."""
import argparse
from pathlib import Path
from mini_llm.training import TrainingConfig, train

def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--context", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--output", default="mini_llm.pt")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--resume")
    p.add_argument("--token-store", type=Path, help="Nouveau dossier de stockage tokenisé")
    p.add_argument("--audit-overlap", action="store_true")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--metrics", type=Path, help="Nouveau journal JSONL de configuration et métriques")
    p.add_argument("--target", choices=["auto","cpu","cuda"], default="auto")
    a = p.parse_args()
    try:
        train(TrainingConfig(**vars(a)))
    except ValueError as exc:
        p.error(str(exc))

if __name__ == "__main__":
    main()
