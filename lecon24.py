"""Planifier ou exécuter un export GGUF, puis mesurer une réponse locale."""
import argparse
import json
import time
from pretrained_llm.gguf import commands,convert,LocalServerBackend

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    for action in ("plan","convert"):
        q=sub.add_parser(action)
        q.add_argument("model")
        q.add_argument("converter")
        q.add_argument("quantizer")
        q.add_argument("output")
        q.add_argument("--kind",default="Q4_K_M")
    merge=sub.add_parser("merge")
    merge.add_argument("base")
    merge.add_argument("adapter")
    merge.add_argument("output")
    probe=sub.add_parser("probe")
    probe.add_argument("--url",default="http://127.0.0.1:8080")
    probe.add_argument("--model",default="local-llm")
    probe.add_argument("--message",default="Bonjour !")
    probe.add_argument("--max-tokens",type=int,default=32)
    a=p.parse_args()
    if a.action=="plan":
        result=commands(a.model,a.converter,a.quantizer,"temporary-f16.gguf",a.output,a.kind)
    elif a.action=="convert":
        result=convert(a.model,a.converter,a.quantizer,a.output,a.kind)
    elif a.action=="merge":
        from pretrained_llm.adaptation import merge_export
        result=merge_export(a.base,a.adapter,a.output)
    else:
        backend=LocalServerBackend(a.url,a.model)
        start=time.perf_counter()
        answer=backend.reply([{"role":"user","content":a.message}],a.max_tokens)
        result={"answer":answer,"elapsed_seconds":time.perf_counter()-start}
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
