"""Leçon 11 : apprentissage supervisé de la personnalité."""
import argparse
from mini_llm.checkpoint import load_model
from mini_llm.dialogue import example, fine_tune

def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("dialogues")
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--output",default="adapted_mini.pt")
    p.add_argument("--seed",type=int,default=7)
    a=p.parse_args()
    try:
        fine_tune(a.checkpoint, a.dialogues, a.epochs, a.output, a.seed)
    except ValueError as exc:
        p.error(str(exc))

if __name__ == "__main__":
    main()
