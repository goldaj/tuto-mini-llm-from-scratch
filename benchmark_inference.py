"""Mesurer le débit avec et sans cache sur le même checkpoint."""
import argparse
import statistics
import time
import torch
from mini_llm.checkpoint import load_model
from mini_llm.generation import generate_ids

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if min(args.tokens, args.repeats) <= 0:
        parser.error("Valeurs positives requises")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA indisponible")
    model, tokenizer, _ = load_model(args.checkpoint)
    model.to(args.device).eval()
    prompt = tokenizer.prompt("Bonjour !")
    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()
    print("PyTorch", torch.__version__, "device", args.device,
          "context", model.context, "prompt", len(prompt))
    for cached in (False, True):
        rates = []
        for i in range(args.repeats+1):
            torch.manual_seed(7+i)
            sync()
            start = time.perf_counter()
            result = generate_ids(model, tokenizer, prompt, args.tokens,
                                  return_tokens=True, use_cache=cached)
            sync()
            elapsed = time.perf_counter()-start
            if i:
                rates.append(len(result)/elapsed)
        print("cache", cached, "tokens/s median", statistics.median(rates),
              "samples", rates)

if __name__ == "__main__":
    main()
