import torch
from torch import nn
NAME='V2.2_20261215_spatial'

def pixels(image):
    from PIL import Image
    import numpy as np
    with Image.open(image) as im:
        return torch.tensor(np.asarray(im.convert("RGB").resize((128,96))).copy()).permute(2,0,1).float()/255

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(5766))
        self.register_buffer('std',torch.ones(5766))
        self.conv=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.BatchNorm2d(16),nn.GELU(),
            nn.Conv2d(16,24,5,2,2),nn.BatchNorm2d(24),nn.GELU(),nn.Conv2d(24,32,3,2,1),
            nn.BatchNorm2d(32),nn.GELU(),nn.Conv2d(32,16,3,1,1),nn.GELU(),nn.Flatten(),
            nn.Linear(16*12*16,96),nn.LayerNorm(96),nn.GELU())
        self.action=nn.Sequential(nn.Linear(113,96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,11))

    def fit(self,z,q):
        x=torch.cat((z,q),1)
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0).clamp_min(1e-5))
        self.std[-6:].clamp_min_(3)

    def forward(self,a,z,q,image):
        x=(torch.cat((z,q),1)-self.mean)/self.std
        return .15*a+self.action(torch.cat((self.conv(image),x[:,-6:],a),1))

class Direct22:
    def __init__(self,enc,root):
        from v20_policy import V20,DIR,trainable
        from safetensors.torch import load_file
        self.enc=enc
        self.m=V20(enc,root/DIR,refine=False).m
        weights=load_file(root/NAME/'expert.safetensors')
        if set(weights)!={k for k,p in self.m.named_parameters() if trainable(k)}:
            raise ValueError("Incomplete V2.2 action weights")
        self.m.load_state_dict(weights,strict=False)
        self.head=Head().cuda().eval()
        self.head.load_state_dict(load_file(root/NAME/'head.safetensors'))

    @torch.inference_mode()
    def near(self,r):
        from v20_policy import encode,expert,context,decode
        row=dict(task=2,image=r['image'],instruction=r['instruction'],state=r['state'])
        pad,kv=encode(self.enc,[row])
        a=expert(self.m,pad,kv)
        pred=self.head(a,context(kv,pad),a.new_tensor([row['state']]),pixels(r['image'])[None].cuda())
        if not torch.isfinite(pred).all():raise ValueError("V2.2 模型输出无效")
        result=decode(pred[0].cpu().numpy(),2)
        result['phase']=dict(align='align_horizontally',descend='descend_small_step',
                             close_check='ready_for_closure_check',review='observation_unreliable')[result['phase']]
        return dict(result,candidate='smolvla_direct22',expert_only=decode(a[0].cpu().numpy(),2))
