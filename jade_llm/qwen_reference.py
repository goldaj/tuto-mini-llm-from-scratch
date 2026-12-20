"""Lecture pédagogique des poids Qwen3 denses, sans cache KV ni variantes RoPE."""
import math

def reference_logits(config, state, ids):
    import torch
    import torch.nn.functional as F
    c = config.to_dict() if hasattr(config,"to_dict") else config
    if (c.get("model_type") != "qwen3" or c.get("rope_scaling") or c.get("use_sliding_window")
            or c.get("hidden_act") != "silu"):
        raise ValueError("Référence limitée à Qwen3 dense, RoPE standard et SwiGLU")
    heads = c["num_attention_heads"]
    kv = c["num_key_value_heads"]
    dim = c.get("head_dim") or c["hidden_size"] // heads
    if dim % 2 or heads % kv or ids.ndim != 2 or not ids.numel():
        raise ValueError("Dimensions incompatibles")
    if ids.shape[1] > c["max_position_embeddings"]:
        raise ValueError("Contexte trop long")
    def linear(x, key):
        return F.linear(x,state[key+".weight"],state.get(key+".bias"))
    def rms(x,key):
        xf = x.float()
        norm = xf * torch.rsqrt(xf.square().mean(-1,keepdim=True)+c["rms_norm_eps"])
        return norm.to(x.dtype) * state[key+".weight"]
    x = F.embedding(ids,state["model.embed_tokens.weight"])
    b,t = ids.shape
    inv = 1.0 / (c["rope_theta"] ** (torch.arange(0,dim,2,device=ids.device,dtype=torch.float32)/dim))
    angles = torch.outer(torch.arange(t,device=ids.device,dtype=torch.float32), inv)
    angles = torch.cat((angles,angles),dim=-1)
    cos,sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    def rotate(z):
        left,right = z.chunk(2,dim=-1)
        return z*cos + torch.cat((-right,left),dim=-1)*sin
    for i in range(c["num_hidden_layers"]):
        layer=f"model.layers.{i}."
        h=rms(x,layer+"input_layernorm")
        att=layer+"self_attn."
        q=rms(linear(h,att+"q_proj").reshape(b,t,heads,dim),att+"q_norm").transpose(1,2)
        k=rms(linear(h,att+"k_proj").reshape(b,t,kv,dim),att+"k_norm").transpose(1,2)
        v=linear(h,att+"v_proj").reshape(b,t,kv,dim).transpose(1,2)
        q,k=rotate(q),rotate(k)
        k=k.repeat_interleave(heads//kv,dim=1)
        v=v.repeat_interleave(heads//kv,dim=1)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=1/math.sqrt(dim))
        x=x+linear(a.transpose(1,2).reshape(b,t,heads*dim),att+"o_proj")
        h=rms(x,layer+"post_attention_layernorm")
        mlp=layer+"mlp."
        x=x+linear(F.silu(linear(h,mlp+"gate_proj"))*linear(h,mlp+"up_proj"),mlp+"down_proj")
    x=rms(x,"model.norm")
    return F.linear(x,state.get("lm_head.weight",state["model.embed_tokens.weight"]))

def compare(model, ids):
    import torch
    model.eval()
    with torch.no_grad():
        expected=model(ids,use_cache=False).logits
        actual=reference_logits(model.config,model.state_dict(),ids)
        torch.testing.assert_close(actual,expected,rtol=1e-4,atol=2e-5)
        return {"shape":list(actual.shape),"max_abs_error":(actual-expected).abs().max().item()}
