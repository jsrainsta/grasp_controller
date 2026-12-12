"""V2.0: one deterministic SmolVLA action expert, shared by five tasks."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import train_full_chain_v1 as v1
from safetensors.torch import load_file

DIR='V2.0_20261212'
TASKS=('select','hover','near','lift','verify')
NAMES=('阿昔洛韦乳膏','红霉素软膏','丁酸氢化可的松乳膏')
PROMPTS=('指出目标中心','移动到盒子上方','判断下一步夹爪动作','提起药盒','检查是否抓起')
PHASES=('align','descend','close_check','review')
CENTER=np.array([[320,240,0],[200,0,10],[0,0,0],[0,0,20],[0,0,0]])
SCALE=np.array([[160,120,1],[35,30,30],[6,6,8],[2,2,2],[1,1,1]])


def encode(enc,rows):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    tok=enc.vision.processor.tokenizer
    tok.padding_side='left'
    tok.pad_token=tok.pad_token or tok.eos_token
    words=[PROMPTS[r['task']]+'。'+r['instruction'] for r in rows]
    tokens=tok(words,padding='max_length',max_length=64,truncation=True,return_tensors='pt').to('cuda')
    batch=[]
    for r in rows:
        with Image.open(r['image']) as im:
            rgb=im.convert('RGB')
            if r.get('previous'):
                with Image.open(r['previous']) as prev:
                    both=Image.new('RGB',(640,480))
                    both.paste(prev.convert('RGB').resize((320,480)))
                    both.paste(rgb.resize((320,480)),(320,0))
                    rgb=both
            batch.append(torch.from_numpy(np.array(rgb)).permute(2,0,1))
    x=torch.stack(batch).float().cuda()/255
    state=torch.tensor([r['state'] for r in rows],device='cuda',dtype=torch.float32)
    state=(state-500)/100
    inputs={'observation.images.k210':x,'observation.state':state}
    images,masks=enc.model.prepare_images(inputs)
    m=enc.model.model
    emb,pad,att=m.embed_prefix(images,masks,tokens.input_ids,tokens.attention_mask.bool(),state=enc.model.prepare_state(inputs))
    _,kv=enc.vision.forward(attention_mask=make_att_2d_masks(pad,att),position_ids=pad.cumsum(1)-1,
             past_key_values=None,inputs_embeds=[emb,None],use_cache=True,fill_kv_cache=True)
    return pad,kv


def expert(m,pad,kv):
    # Learn the one-step action from the fixed zero initial latent, without sampling.
    b=len(pad)
    z=torch.zeros(b,1,32,device=pad.device)
    return -m.denoise_step(pad,kv,z,torch.ones(b,device=pad.device))[:,0,:11]


def decode(out,task):
    action=out[:3]*SCALE[task]+CENTER[task]
    if task==0:return dict(center=action[:2].tolist())
    if task==1:return dict(xyz=action.tolist())
    if task==2:return dict(delta_mm=action.tolist(),phase=PHASES[int(out[3:7].argmax())],
                           remaining_mm=(out[7:10]*[15,8,35]).tolist())
    if task==3:return dict(delta_mm=action.tolist())
    return dict(held=bool(out[10]>0),score=float(out[10]))


def context(kv,pad):
    v=kv[0]['value_states'].flatten(2).float()
    visual=v[:,:64].reshape(len(v),4,2,4,2,320).mean((2,4)).flatten(1)
    lang=v[:,64:-1]
    valid=pad[:,64:-1,None]
    text=(lang*valid).sum(1)/valid.sum(1).clamp_min(1)
    return torch.cat([visual,text,v[:,-1]],1)


class Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        nn=torch.nn
        self.register_buffer('mean',torch.zeros(5760))
        self.register_buffer('std',torch.ones(5760))
        self.visual=nn.Sequential(nn.Linear(5120,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.2))
        self.side=nn.Sequential(nn.Linear(640,64),nn.LayerNorm(64),nn.GELU())
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(171,96),nn.GELU(),nn.Linear(96,11)) for _ in TASKS])

    def forward(self,raw,z,t):
        z=(z-self.mean)/self.std
        inp=torch.cat([self.visual(z[:,:5120]),self.side(z[:,5120:]),raw],1)
        return torch.stack([head(inp) for head in self.heads],1)[torch.arange(len(t)),t]+.15*raw


def near_features(old,priors):
    d=torch.as_tensor(np.array(priors),device=old.device,dtype=old.dtype)/old.new_tensor([15,8,35])
    return torch.cat([old*.2,d,d.abs()],1)


def axes(up,length):
    u=np.asarray(up,float)
    u=u/np.linalg.norm(u)
    x=np.asarray(length,float)
    x=x-u*(x@u)
    x=x/np.linalg.norm(x)
    return np.stack((x,np.cross(u,x),u))


def local_features(old,d):
    norm=d/d.new_tensor([15,4,25])
    return torch.cat([old*.035,norm,norm.abs()],1)


class NearRefiner(torch.nn.Sequential):
    def __init__(self):
        nn=torch.nn
        super().__init__(nn.Linear(17,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,48),nn.GELU(),nn.Linear(48,11))


class V20:
    def __init__(self,enc,path,refine=True):
        import copy
        self.enc=enc
        # Copy only modules changed in V2.0; shared vision/text remain read-only.
        self.m=copy.copy(enc.model.model)
        self.m._modules=self.m._modules.copy()
        self.m.vlm_with_expert=copy.copy(enc.vision)
        self.m.vlm_with_expert._modules=enc.vision._modules.copy()
        self.m.vlm_with_expert.lm_expert=copy.deepcopy(enc.vision.lm_expert)
        self.m.vlm_with_expert.lm_expert.layers[15].float()
        self.m.vlm_with_expert.lm_expert.norm.float()
        self.m.action_out_proj=copy.deepcopy(enc.model.model.action_out_proj)
        weights=load_file(path/'expert2.safetensors')
        params=dict(self.m.named_parameters())
        expected={k for k in params if trainable(k)}
        if set(weights)!=expected:raise ValueError('V2.0 expert weights incomplete')
        with torch.no_grad():
            for k,t in weights.items():params[k].copy_(t)
        self.m.eval()
        self.adapter=Adapter().cuda().eval()
        self.adapter.load_state_dict(load_file(path/'adapter.safetensors'))
        if refine:
            self.refiner=NearRefiner().cuda().eval()
            self.refiner.load_state_dict(load_file(path/'local.safetensors'))
            with np.load(path/'distance.npz') as data:
                self.distance=dict(data)

    @torch.no_grad()
    def infer(self,task,*,scene=None,**row):
        pad,kv=encode(self.enc,[dict(row,task=task)])
        pred=self.adapter(expert(self.m,pad,kv),context(kv,pad),[task])
        if task==2 and scene is not None:
            from near_v14 import estimate
            frame=axes(scene['up'],scene['length_axis'])
            d=estimate(self.distance,self.enc.images([row['image']])[0],row['state'],
                       scene['target'],scene['top_mm'],scene['up'])
            pred=self.refiner(local_features(pred,pred.new_tensor((frame@d)[None])))
            for sl,scale in [(slice(0,3),[6,6,8]),(slice(7,10),[15,8,35])]:
                s=pred.new_tensor(scale)
                pred[:,sl]=(pred[:,sl]*s)@pred.new_tensor(frame)/s
        out=pred[0].cpu().numpy()
        if not np.isfinite(out).all():raise ValueError('V2.0 returned nonfinite output')
        return decode(out,task)


def trainable(name):
    return name.startswith(('vlm_with_expert.lm_expert.layers.15.',
                            'vlm_with_expert.lm_expert.norm.', 'action_out_proj.'))

