"""Reconstituer l'inférence Qwen3 à partir de ses tenseurs, puis comparer."""
import argparse
import json

def tiny_model(seed=7,context=32):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=32, hidden_size=24, intermediate_size=48, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=6,
                      max_position_embeddings=context, tie_word_embeddings=True)
    return Qwen3ForCausalLM(cfg).eval()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",help="Checkpoint local vérifié ; sinon modèle miniature aléatoire")
    a=p.parse_args()
    import torch
    from pretrained_llm.qwen_reference import compare
    if a.model:
        from pretrained_llm.hf_backend import load_local
        model,tok=load_local(a.model)
        ids=tok("Bonjour Assistant",return_tensors="pt")["input_ids"]
    else:
        model=tiny_model()
        ids=torch.tensor([[1,2,3,4]])
    print(json.dumps(compare(model.float().cpu(),ids),indent=2))

if __name__=="__main__":
    main()
