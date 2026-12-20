"""Entraîner uniquement des adaptateurs PEFT ; CPU ou QLoRA CUDA explicite."""
import json
from pathlib import Path
import tempfile
from mini_llm.evaluation import normalized, jsonl
from .artifacts import MANIFEST, sha256, verify, inventory
from .hf_backend import load_local
from .persona import conversation

ADAPTER_MANIFEST="adapter-run.json"

def supervised_example(tokenizer,row,max_length,profile=None):
    if not isinstance(row,dict) or not all(isinstance(row.get(k),str) and row[k].strip() for k in ("user","assistant")):
        raise ValueError("Dialogue user/assistant requis")
    if row.get("source")!="synthetic-demo" and not all(isinstance(row.get(k),str) and row[k].strip() for k in ("source","reviewer_note")):
        raise ValueError("Utiliser les données de démonstration ou le corpus relu de la leçon 19")
    history=row.get("history",[])
    messages=conversation(profile,row["user"],history) if profile else [*history,{"role":"user","content":row["user"]}]
    prefix=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
    answer=tokenizer.encode(row["assistant"],add_special_tokens=False)
    if not answer or tokenizer.eos_token_id is None:
        raise ValueError("Réponse tokenisée vide ou EOS absent")
    target=answer+[tokenizer.eos_token_id]
    ids=list(prefix)+target
    if len(ids)>max_length: raise ValueError("Dialogue trop long ; aucune troncature silencieuse")
    return ids,[-100]*len(prefix)+target

def index_adapter(path):
    return {k:v for k,v in inventory(path).items() if k!=ADAPTER_MANIFEST}

def train_adapter(base,dialogues,output,*,steps=10,rank=4,lr=2e-4,seed=7,max_length=512,
                  target="cpu",qlora=False,profile=None,heldout=None):
    import math, random, torch
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    if steps<1 or rank<1 or not math.isfinite(lr) or lr<=0 or max_length<2:
        raise ValueError("Hyperparamètres invalides")
    if target not in ("cpu","cuda") or (target=="cuda" and not torch.cuda.is_available()):
        raise ValueError("Périphérique indisponible")
    if qlora and target!="cuda": raise ValueError("QLoRA : CUDA compatible et bitsandbytes requis")
    output=Path(output)
    if output.exists(): raise ValueError("Nouvelle destination requise")
    if not output.parent.exists(): raise ValueError("Créer le dossier parent")
    torch.manual_seed(seed)
    rows=jsonl(dialogues)
    if not rows: raise ValueError("Corpus vide")
    if heldout:
        excluded={normalized(row["user"]) for row in jsonl(heldout)}
        families={row["family"] for row in jsonl(heldout)}
        if any(normalized(row.get("user","")) in excluded or row.get("family") in families for row in rows):
            raise ValueError("Recouvrement train/test")
    base_sha=sha256(Path(base)/MANIFEST)
    if qlora:
        from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
        verify(base)
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=dtype)
        tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,
                    use_safetensors=True,quantization_config=quant,device_map={"":0},torch_dtype=dtype)
        model=prepare_model_for_kbit_training(model)
    else:
        model,tokenizer=load_local(base)
        model.to(target)
    budget=min(max_length,getattr(model.config,"max_position_embeddings",max_length))
    examples=[supervised_example(tokenizer,row,budget,profile) for row in rows]
    model=get_peft_model(model,LoraConfig(r=rank,lora_alpha=2*rank,target_modules=["q_proj","v_proj"],
                                         task_type="CAUSAL_LM",lora_dropout=0.0))
    model.config.use_cache=False
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    if not params: raise ValueError("Aucun paramètre entraînable")
    opt=torch.optim.AdamW(params,lr=lr)
    rng=random.Random(seed)
    losses=[]
    for _ in range(steps):
        ids,labels=rng.choice(examples)
        x=torch.tensor([ids],device=target)
        y=torch.tensor([labels],device=target)
        opt.zero_grad()
        loss=model(input_ids=x,labels=y,attention_mask=torch.ones_like(x)).loss
        if not torch.isfinite(loss): raise FloatingPointError("Perte non finie")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach().cpu()))
    report=dict(version=1,base_manifest_sha256=base_sha,dataset_sha256=sha256(dialogues),
                qlora=qlora,target=target,steps=steps,rank=rank,lr=lr,seed=seed,
                max_length=budget,trainable=sum(p.numel() for p in params),
                total=sum(p.numel() for p in model.parameters()),train_losses=losses,
                profile=profile,heldout_sha256=sha256(heldout) if heldout else None)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged=Path(tmp)/"adapter"
        model.save_pretrained(staged,safe_serialization=True)
        report["files"]=index_adapter(staged)
        (staged/ADAPTER_MANIFEST).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        if output.exists(): raise ValueError("Nouvelle destination requise")
        staged.rename(output)
    return report

def load_adapted(base,adapter):
    from peft import PeftModel
    root=Path(adapter)
    data=json.loads((root/ADAPTER_MANIFEST).read_text(encoding="utf-8"))
    if (data.get("version")!=1 or data.get("base_manifest_sha256")!=sha256(Path(base)/MANIFEST)
            or data.get("files")!=index_adapter(root) or not (root/"adapter_model.safetensors").is_file()):
        raise ValueError("Adaptateur incompatible ou altéré")
    model,tok=load_local(base)
    return PeftModel.from_pretrained(model,root,is_trainable=False,local_files_only=True).eval(),tok

def merge_export(base,adapter,output):
    """Fusion en précision non quantifiée avant export GGUF ; coût RAM explicite."""
    from .artifacts import write_manifest
    output=Path(output)
    if output.exists(): raise ValueError("Nouvelle destination requise")
    source=verify(base)
    model,tok=load_adapted(base,adapter)
    merged=model.merge_and_unload()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged=Path(tmp)/"merged"
        merged.save_pretrained(staged,safe_serialization=True)
        tok.save_pretrained(staged)
        derivation={"base_manifest_sha256":sha256(Path(base)/MANIFEST),
                    "adapter_manifest_sha256":sha256(Path(adapter)/ADAPTER_MANIFEST)}
        (staged/"derivation.json").write_text(json.dumps(derivation,indent=2),encoding="utf-8")
        manifest=write_manifest(staged,"local-merge:"+source["repo"],source["revision"],source["license"])
        if output.exists(): raise ValueError("Nouvelle destination requise")
        staged.rename(output)
    return manifest
