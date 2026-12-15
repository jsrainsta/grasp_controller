import torch
from torch import nn
def closure():
    return nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
def inputs(a,h,z):
    return [*a,h/20,(z-20)/2,(h-z)/5]

class Direct23:
    def __init__(self,base,folder):
        from safetensors.torch import load_file
        import json
        self.base=base
        self.net=closure().eval()
        self.net.load_state_dict(load_file(folder/'close.safetensors'))
        self.threshold=json.loads((folder/'closure.json').read_text(encoding='utf8'))['threshold']

    @torch.inference_mode()
    def near(self,r):
        result,a=self.base.near(r,return_features=True)
        h,z=r['height_mm'],r['target_height_mm']
        x=torch.tensor(inputs(a,h,z),dtype=torch.float32)
        prob=self.net(x).sigmoid().item()
        if not torch.isfinite(x).all() or not 0<=prob<=1:
            raise ValueError('V2.3 高度或闭爪输出无效')
        result.update(candidate='smolvla_direct23',close_score=prob,base_phase=result['phase'],
                      height_mm=h,target_height_mm=z,z_error_mm=h-z)
        if prob>=self.threshold:
            result['phase']='ready_for_closure_check'
        elif result['phase']=='ready_for_closure_check':
            result['phase']='observation_unreliable'
        return result

