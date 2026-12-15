import torch
from torch import nn
NAME='V2.2_20261215_native'

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.action=nn.Sequential(nn.Linear(11,48),nn.GELU(),nn.Linear(48,11))

    def fit(self,z,q):
        pass

    def forward(self,a,z,q):
        return a+self.action(a)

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
    def near(self,r,*,return_features=False):
        from v20_policy import encode,expert,context,decode
        row=dict(task=2,image=r['image'],instruction=r['instruction'],state=r['state'])
        pad,kv=encode(self.enc,[row])
        a=expert(self.m,pad,kv)
        pred=self.head(a,context(kv,pad),a.new_tensor([row['state']]))
        if not torch.isfinite(pred).all():raise ValueError("V2.2 模型输出无效")
        result=decode(pred[0].cpu().numpy(),2)
        result['phase']=dict(align='align_horizontally',descend='descend_small_step',
                             close_check='ready_for_closure_check',review='observation_unreliable')[result['phase']]
        response=dict(result,candidate='smolvla_direct22',expert_only=decode(a[0].cpu().numpy(),2))
        return (response,pred[0].tolist()) if return_features else response
