"""LoRA manuel : W reste gelée et ΔW = (alpha/r) B A."""
import torch
from torch import nn
from torch.nn import functional as F

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=2, alpha=2.0):
        super().__init__()
        if not 1<=rank<=min(base.in_features,base.out_features) or alpha<=0:
            raise ValueError("Rang ou alpha invalide")
        self.base=base.requires_grad_(False)
        self.a=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=base.weight.dtype))
        self.b=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=base.weight.dtype))
        nn.init.normal_(self.a,std=0.1)
        self.scale=alpha/rank
    def forward(self,x):
        return self.base(x)+self.scale*F.linear(F.linear(x,self.a),self.b)
    def merged_weight(self):
        return self.base.weight+self.scale*(self.b@self.a)

def experiment(steps=100,seed=7):
    if steps<1: raise ValueError("Pas positif requis")
    torch.manual_seed(seed)
    base=nn.Linear(8,6)
    model=LoRALinear(base,rank=2)
    x=torch.randn(32,8)
    with torch.no_grad():
        y=base(x)+F.linear(x,torch.randn(6,1)@torch.randn(1,8)*0.25)
    original=base.weight.detach().clone()
    opt=torch.optim.Adam([model.a,model.b],lr=.05)
    initial=F.mse_loss(model(x),y).item()
    for _ in range(steps):
        opt.zero_grad()
        loss=F.mse_loss(model(x),y)
        loss.backward()
        opt.step()
    final=F.mse_loss(model(x),y).item()
    torch.testing.assert_close(original,base.weight,rtol=0,atol=0)
    torch.testing.assert_close(model(x),F.linear(x,model.merged_weight(),base.bias))
    return dict(initial_loss=initial,final_loss=final,trainable=sum(p.numel() for p in (model.a,model.b)),
                frozen=sum(p.numel() for p in base.parameters()))
