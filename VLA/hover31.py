"""V3.1 multimodal hover policy. Action is in the object frame (base axes, mm)."""
import numpy as np
import torch
from torch import nn

def inputs(row):
    top=np.array(row['scene']['top'])
    start=np.array(row['start'][:3])
    box=np.array(row['box'])
    return np.r_[top,top-start,box,(np.array(row['state'][2:])-500),row['scene']['cost'],
                 float(row['target']=='omeprazole_bottle')]

class Action(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(5787))
        self.register_buffer('sd',torch.ones(5787))
        self.visual=nn.Sequential(nn.Linear(5120,24),nn.LayerNorm(24),nn.GELU(),nn.Dropout(.2))
        self.text=nn.Sequential(nn.Linear(640,12),nn.LayerNorm(12),nn.GELU())
        self.head=nn.Sequential(nn.Linear(63,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4))
        self.register_buffer('bias',torch.zeros(2,4))
    def forward(self,x):
        z=((x-self.mu)/self.sd).clamp(-3,3)
        h=torch.cat([self.visual(z[:,:5120]),self.text(z[:,5120:5760]),z[:,5760:]],1)
        return self.bias[x[:,-1].long()]+self.head(h)*5

def features(policy,rows):
    from v20_policy import encode,context,expert
    pad,kv=encode(policy.encoder,rows)
    return torch.cat([context(kv,pad),expert(policy.direct22.m,pad,kv)],1)

class Hover31:
    def __init__(self,folder):
        from safetensors.torch import load_file
        self.model=nn.ModuleList([Action() for _ in range(8)]).eval()
        self.model.load_state_dict(load_file(folder/'ensemble.safetensors'))

    @torch.inference_mode()
    def predict(self,p,r,scene,box,target,start):
        row=dict(task=1,image=r['image'],state=r['state'],instruction=r['instruction'],
                 scene=scene,box=box,target=target,start=start)
        vec=torch.as_tensor(inputs(row),dtype=torch.float32)
        x=torch.cat([features(p,[row]).cpu()[0],vec])[None]
        out=torch.stack([m(x) for m in self.model]).mean(0)[0].numpy()
        if not np.isfinite(out).all():raise ValueError("V3.1 悬停输出异常")
        return dict(goal=[*np.add(scene['top'],out[:3]).tolist(),float(out[3])],
                    action31=out.tolist(),scene=scene)
