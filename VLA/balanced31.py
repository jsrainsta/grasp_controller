"""Offline only. Fit the V3.1 action head on frozen SmolVLA features."""
from hover31 import *
from pathlib import Path
from safetensors.torch import save_file
import copy,json
H=Path(__file__).with_name('V3.1_20261217')
O=Path('E:/medicine_vla/training')/H.name
rows=json.loads((H/'data.json').read_text(encoding='utf8'))
torch.set_num_threads(3)
torch.manual_seed(312)
F=torch.load(O/'features.pt',map_location='cpu',weights_only=True)
x=torch.cat([F,torch.tensor(np.stack(list(map(inputs,rows))),dtype=torch.float32)],1)
y=torch.tensor(np.stack([np.r_[np.subtract(r['label'],r['scene']['top']),r['pitch']] for r in rows]),dtype=torch.float32)
b=x[:,-1].bool()
train=torch.tensor([r['split']=='train' for r in rows])
test=torch.tensor([r['split']=='test' for r in rows])
val=~(test|train)
# Historical cap/label confusion can produce large radial offsets. Preserve
# those examples for audit, but do not train to deliberately miss the shaft.
train &= ~b | (y[:,:2].norm(dim=1)<=5)
print('examples',train.sum(),(train&b).sum(),x.shape)
m=Action()
m.mu.copy_(x[train].mean(0))
m.sd.copy_(x[train].std(0).clamp(min=1e-5))
for i in range(2):m.bias[i]=y[train&(b==bool(i))].median(0).values
opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.02)
history=[]
best=None
for step in range(201):
    if step%10==0:
        m.eval()
        with torch.no_grad():
            p=m(x)
            e=(p-y)[:,:3].norm(dim=1)
            score=e[val].mean().item()+.15*e[train].mean().item()
            history.append(dict(step=step,train=e[train].mean().item(),validation=e[val].mean().item()))
            if best is None or score<best[0]:
                best=(score,step,copy.deepcopy(m.state_dict()))
    m.train()
    sample=train.nonzero().flatten()[torch.randint(int(train.sum()),(48,))]
    batch=x[sample].clone()
    answer=y[sample].clone()
    # Randomize the measured pose, retain the same demonstration.
    noise=torch.randn(len(batch),3)*torch.tensor([1.2,.5,1.8])
    noise[b[sample]]*=.15
    batch[:,5771:5774]+=noise
    batch[:,5774:5777]+=noise
    answer[:,:3]-=noise
    batch[:,5777:5781]+=torch.randn(len(batch),4)*4
    batch[:,:5771]=torch.where(torch.rand(len(batch),1)<.3,m.mu[:5771],batch[:,:5771])
    batch[:,:5771]+=.20*m.sd[:5771]*torch.randn(len(batch),5771)
    pred=m(batch)
    loss=nn.functional.smooth_l1_loss(pred,answer,beta=1.5)
    opt.zero_grad();loss.backward();opt.step()
m.load_state_dict(best[2]);m.eval()
print('selected',best[1])
save_file(m.state_dict(),O/'balanced.safetensors')
with torch.no_grad():
    a=m(x)
    z=x.clone();z[:,:5771]=m.mu[:5771]
    blank=m(z)
    for i,r in enumerate(rows):
        r['action']=a[i].tolist()
        r['eligible']=bool(train[i])
        r['blank']=blank[i].tolist()
    for subset in [test&~b,test&b]:
        print('test', (a-y)[subset,:3].norm(dim=1).mean(),(blank-y)[subset,:3].norm(dim=1).mean(),a[subset].mean(0))
(H/'balanced.json').write_text(json.dumps(dict(step=best[1],history=history,rows=rows),ensure_ascii=False,indent=1),encoding='utf8')
