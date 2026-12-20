"""LLM local : terminal ou interface JSONL pour une application."""
import argparse
import json
import sys
from pretrained_llm.persona import DEFAULT_PROFILE,load_profile
from pretrained_llm.chat import ChatEngine,MiniBackend
from pretrained_llm.memory import Memory

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",choices=["mini","hf","server"],required=True)
    p.add_argument("--model",required=True,help="Checkpoint mini, dossier HF ou alias serveur")
    p.add_argument("--adapter",help="Adaptateur local (HF uniquement)")
    p.add_argument("--profile",default=DEFAULT_PROFILE)
    p.add_argument("--url",default="http://127.0.0.1:8080")
    p.add_argument("--memory")
    p.add_argument("--max-turns",type=int,default=4)
    p.add_argument("--max-tokens",type=int,default=64)
    p.add_argument("--jsonl",action="store_true")
    a=p.parse_args()
    if a.adapter and a.backend!="hf": p.error("Adaptateur HF uniquement")
    if hasattr(sys.stdout,"reconfigure"): sys.stdout.reconfigure(errors="backslashreplace")
    if a.backend=="mini":
        backend=MiniBackend(a.model)
        print("Le modèle mini ignore la persona système et les faits.",file=sys.stderr)
    elif a.backend=="hf":
        from pretrained_llm.hf_backend import HFBackend
        if a.adapter:
            from pretrained_llm.adaptation import load_adapted
            model,tok=load_adapted(a.model,a.adapter)
            backend=HFBackend(model=model,tokenizer=tok)
        else: backend=HFBackend(a.model)
    else:
        from pretrained_llm.gguf import LocalServerBackend
        backend=LocalServerBackend(a.url,a.model)
    engine=ChatEngine(backend,load_profile(a.profile),Memory(a.memory) if a.memory else None,a.max_turns,a.max_tokens)
    if a.jsonl:
        for line in sys.stdin:
            try: result=engine.request(json.loads(line))
            except (ValueError,OSError) as exc: result={"ok":False,"error":str(exc)}
            print(json.dumps(result,ensure_ascii=True),flush=True)
    else:
        while True:
            try: user=input("Vous : ")
            except (EOFError,KeyboardInterrupt): break
            if user=="/quit": break
            if user=="/reset": engine.reset(); continue
            try: print("Assistant :",json.dumps(engine.reply(user),ensure_ascii=False)[1:-1])
            except (ValueError,OSError) as exc: print("Erreur :",exc)

if __name__=="__main__":
    main()
