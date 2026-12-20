"""Modèle local Transformers : ne jamais télécharger implicitement."""
from .artifacts import verify

def load_local(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    verify(path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True)
    return model.eval(), tokenizer
