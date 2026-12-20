"""Recette 14–25 miniature, réelle sur CPU mais non représentative de qualité."""
import json
from pathlib import Path
import tempfile
from pretrained_llm.catalog import estimates
from pretrained_llm.demo import tiny_fixture
from pretrained_llm.artifacts import verify,sha256,MANIFEST
from pretrained_llm.hf_backend import load_local,HFBackend
from pretrained_llm.qwen_reference import compare
from pretrained_llm.comparison import evaluate,write_evaluation
from pretrained_llm.persona import load_profile,conversation
from pretrained_llm.teacher import propose,compile_reviewed
from pretrained_llm.lora_manual import experiment
from pretrained_llm.adaptation import train_adapter,load_adapted,merge_export
from pretrained_llm.assessment import paired_report
from pretrained_llm.memory import Memory
from pretrained_llm.gguf import commands
from pretrained_llm.chat import ChatEngine
from mini_llm.evaluation import CRITERIA

def main():
    import torch
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        print("14",estimates(4))
        base,other=root/"base",root/"other"
        tiny_fixture(base)
        tiny_fixture(other,seed=8)
        verify(base)
        print("15 manifest OK")
        model,tok=load_local(base)
        print("16",compare(model,torch.tensor([[1,2,3]])))
        del model
        prompts=[dict(id="test1",family="test",user="Bonjour")]
        def candidates():
            for name,path in (("base",base),("autre",other)):
                yield name,sha256(path/MANIFEST),HFBackend(path)
        rows,key=evaluate(prompts,candidates(),2)
        write_evaluation(root/"blind.jsonl",rows,key)
        assert all(row[c] is None for row in rows for c in CRITERIA)
        print("17 comparaison non notée OK")
        profile=dict(name="Assistant",language="français",style=["courte"],principles=["honnête"],scope="Assistant conversationnel de démonstration.")
        assert conversation(profile,"Bonjour")[0]["role"]=="system"
        print("18 persona OK")
        # Teacher fixture explicit ; ne jamais présenter cette note comme humaine.
        class FixtureTeacher:
            def reply(self,messages,max_tokens): return "Salut"
        suggestions=propose([dict(id="train1",family="train",user="Salut Assistant")],prompts,FixtureTeacher(),profile,"fixture")
        assert not suggestions[0]["approved"]
        print("19 proposition non approuvée OK")
        assert experiment()["final_loss"]<experiment()["initial_loss"]
        print("20 adaptation manuelle OK")
        data=root/"train.jsonl"
        data.write_text(json.dumps(dict(user="Salut Assistant",assistant="Bonjour !",source="synthetic-demo"))+"\n",encoding="utf-8")
        adapter=root/"adapter"
        train_adapter(base,data,adapter,steps=2,rank=2,max_length=64,profile=profile)
        model,tok=load_adapted(base,adapter)
        print("21 adaptateur CPU rechargé OK")
        def adapted_candidates():
            yield "base",sha256(base/MANIFEST),HFBackend(base)
            yield "adapted",sha256(adapter/"adapter-run.json"),HFBackend(model=model,tokenizer=tok)
        rows,key=evaluate(prompts,adapted_candidates(),2)
        assert all(row[c] is None for row in rows for c in CRITERIA)
        print("22 comparaison base/adapté sans notes OK")
        memory=Memory(root/"memory.sqlite")
        memory.add("jardin","Le jardin a des roses","fixture")
        assert memory.search("roses")
        print("23 mémoire OK")
        merged=root/"merged"
        merge_export(base,adapter,merged)
        verify(merged)
        assert commands(merged,"convert.py","quantize","f16.gguf","model.gguf")[1][-1]=="Q4_K_M"
        print("24 fusion réelle et plan GGUF OK (pas de conversion binaire)")
        engine=ChatEngine(HFBackend(model=model,tokenizer=tok),profile,max_tokens=2,max_turns=1)
        assert engine.request({"message":"Bonjour"})["ok"]
        assert engine.request({"action":"reset"})["ok"] and not engine.history
        print("25 contrat conversationnel et reset OK")
    print("RECETTE MODÈLES PRÉENTRAÎNÉS 14–25 OK — FIXTURES MINIATURES UNIQUEMENT")

if __name__=="__main__":
    main()
