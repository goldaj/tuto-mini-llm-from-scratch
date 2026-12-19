"""Comparer le coût de génération à seed et checkpoint identiques."""
import argparse
import json
import statistics
import time
import torch
from mini_llm.checkpoint import load_model
from mini_llm.generation import generate_ids
from mini_llm.batching import resolve_device

def benchmark(model, tokenizer, tokens=32, repeats=5, target="cpu"):
    if min(tokens,repeats)<=0:
        raise ValueError("Valeurs positives requises")
    target=resolve_device(target)
    model.to(target).eval()
    prompt=tokenizer.prompt("Bonjour !")
    def sync():
        if target=="cuda": torch.cuda.synchronize()
    results={}
    for cached in (False,True):
        samples=[]
        for i in range(repeats+1):
            torch.manual_seed(7+i)
            sync()
            if target=="cuda": torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            result=generate_ids(model,tokenizer,prompt,tokens,return_tokens=True,use_cache=cached)
            sync()
            elapsed=time.perf_counter()-start
            if i:
                samples.append(dict(tokens=len(result), seconds=elapsed,
                    tokens_per_second=len(result)/max(elapsed,1e-9),
                    cuda_peak_bytes=torch.cuda.max_memory_allocated() if target=="cuda" else None))
        results["cache" if cached else "no_cache"]={"median_tokens_per_second":
            statistics.median(s["tokens_per_second"] for s in samples), "samples":samples}
    return dict(torch_version=str(torch.__version__),device=target,context=model.context,
                prompt_tokens=len(prompt),max_tokens=tokens,repeats=repeats,results=results)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--tokens",type=int,default=32)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    model,tokenizer,_=load_model(args.checkpoint)
    try:
        print(json.dumps(benchmark(model,tokenizer,args.tokens,args.repeats,args.device),indent=2))
    except ValueError as exc:
        parser.error(str(exc))
if __name__=="__main__":
    main()
