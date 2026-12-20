"""Modèle local Transformers : ne jamais télécharger implicitement."""
from .artifacts import verify

def load_local(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    verify(path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True)
    return model.eval(), tokenizer

class HFBackend:
    """Petite interface commune : messages -> réponse, locale et sans outil."""
    def __init__(self, path=None, *, model=None, tokenizer=None):
        if path is not None:
            model,tokenizer=load_local(path)
        if model is None or tokenizer is None:
            raise ValueError("Modèle et tokenizer nécessaires")
        self.model=model.eval()
        self.tokenizer=tokenizer

    def reply(self,messages,max_tokens=64):
        import torch
        if max_tokens<1:
            raise ValueError("Budget de réponse positif requis")
        ids=self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                    return_tensors="pt",enable_thinking=False)
        context=getattr(self.model.config,"max_position_embeddings",None)
        if context and ids.shape[-1]+max_tokens>context:
            raise ValueError("Prompt plus réponse dépasse le contexte")
        ids=ids.to(next(self.model.parameters()).device)
        pad=self.tokenizer.pad_token_id
        if pad is None: pad=self.tokenizer.eos_token_id
        with torch.no_grad():
            output=self.model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,
                                       max_new_tokens=max_tokens,pad_token_id=pad)
        return self.tokenizer.decode(output[0,ids.shape[-1]:],skip_special_tokens=True)
