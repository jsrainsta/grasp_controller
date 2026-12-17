import torch
from torch import nn
import numpy as np

def vision(width):
    return nn.Sequential(nn.Conv2d(width,96,1),nn.GroupNorm(8,96),nn.GELU(),
                         nn.Conv2d(96,64,3,padding=1),nn.GELU(),nn.Conv2d(64,11,1))

def action(width):
    return nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,4))

def decode(out):
    flat=out.flatten(2)
    j=flat[:,0].argmax(1)
    a=flat[torch.arange(len(out)),:,j]
    xy=torch.stack([j%8,j//8],1)+.5
    center=(xy+a[:,1:3])*out.new_tensor([80,60])
    half=a[:,3:5]*out.new_tensor([100,150])
    cap=center+a[:,5:7]*100
    return torch.cat((a[:,:1].sigmoid(),center-half,center+half,cap,a[:,7:8]*150,a[:,8:].argmax(1,keepdim=True)),1)

def state_features(error,height,previous,actual):
    return np.r_[np.asarray(error)/10,(height-20)/40,(height-30)/10,np.asarray(previous)/15,np.asarray(actual)/15]

def language(x):
    return torch.nn.functional.normalize(x,dim=1)

class BottlePolicy:
    def __init__(self,folder,width):
        from safetensors.torch import load_file
        self.features=load_file(folder/'features.safetensors')
        self.det=vision(width).cuda()
        self.motion=action(22)
        for model,key in [(self.det,'vision'),(self.motion,'near')]:
            model.load_state_dict(load_file(folder/(key+'.safetensors')))
            model.eval()
        self.hover=load_file(folder/'hover.safetensors')['weights']

    @torch.inference_mode()
    def process(self,p,r,hover31=None):
        stage=r['stage']
        if stage=='bottle_language':
            from train_smolvla_language_v116 import representations
            x=representations(p.encoder.vision.vlm,p.tokenizer,[r['instruction']])
            score=float(language(x).cpu()@self.features['language'])
            return dict(score=score)
        grid=p.encoder.features([r['image']],relative=True)
        if stage=='bottle_first':
            pred=decode(self.det(grid))[0].tolist()
            if not np.isfinite(pred).all():raise ValueError('无效药瓶预测')
            result=dict(prediction=pred,view=['READY','LOOK_UP','LOOK_DOWN'][int(pred[-1])] if pred[0]>=.1 else 'NOT_FOUND')
            if result['view']=='READY':
                from cap30 import estimate
                scene=estimate(r['image'],r['state'],pred)
                result['scene']=scene
                if hover31 is not None:
                    a=hover31.predict(p,r,scene,pred[1:5],'omeprazole_bottle',r['tcp_mm'])
                    result.update(hover_mm=a['goal'][:3],pitch_deg=a['goal'][3],action31=a['action31'])
                    return result
                result['hover_mm']=hover_input(scene['top'],r['tcp_mm'])@self.hover.numpy()
                result['hover_mm']=result['hover_mm'].tolist()
            return result
        if stage!='bottle_near':raise ValueError('unknown bottle stage')
        f=self.features
        z=((grid.mean((2,3)).cpu()-f['avg'])@f['pcs'].T/f['scale'])[0].numpy()
        x=state_features(r['error'],r['height'],r['previous'],r['actual'])
        inputs=np.r_[x,z*.1,np.array(r.get('context') or z)*.1]
        a=self.motion(torch.tensor(inputs,dtype=torch.float32))
        return dict(delta_mm=(a[:3]*10).tolist(),close_score=a[3].sigmoid().item(),context=z.tolist())

def hover_input(top,tcp):
    return np.r_[1,np.array(top)/100,np.array(tcp)/100]
