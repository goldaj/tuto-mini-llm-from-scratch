"""Génération indépendante de l’interface de chat."""
import math
import torch
from .model import Model
from .tokenizer import BPE

@torch.no_grad()
def generate(model: Model, tok: BPE, prompt: str, max_tokens: int = 64, temperature: float = 0.8) -> str:
    if not math.isfinite(temperature) or temperature <= 0 or max_tokens <= 0:
        raise ValueError("Température positive requise")
    model.eval()
    ids=tok.encode(prompt)
    return generate_ids(model, tok, ids, max_tokens, temperature)

@torch.no_grad()
def generate_ids(model: Model, tok: BPE, ids: list[int], max_tokens: int = 64, temperature: float = 0.8, return_tokens: bool = False, use_cache: bool = True) -> str | list[int]:
    if not math.isfinite(temperature) or temperature <= 0 or max_tokens <= 0:
        raise ValueError("Paramètres de génération invalides")
    model.eval()
    ids=list(ids)
    if not ids:
        raise ValueError("Prompt vide")
    output=[]
    caches = None
    target = next(model.parameters()).device
    for _ in range(max_tokens):
        if use_cache:
            # Positions absolues apprises : reconstruire après glissement.
            if caches is None or len(ids) > model.context:
                x = torch.tensor([ids[-model.context:]], device=target)
                scores, caches = model.with_cache(x)
            else:
                x = torch.tensor([[ids[-1]]], device=target)
                scores, caches = model.with_cache(x, caches)
        else:
            x = torch.tensor([ids[-model.context:]], device=target)
            scores = model(x)
        logits = scores[0,-1].float().clone()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Logits non finis")
        logits[tok.user_token:tok.end_token] = float('-inf')
        logits = (logits - logits.max()) / max(temperature, torch.finfo(logits.dtype).tiny)
        token=torch.multinomial(logits.softmax(-1),1).item()
        if token == tok.end_token:
            break
        ids.append(token)
        output.append(token)
    return output if return_tokens else tok.decode(output)

