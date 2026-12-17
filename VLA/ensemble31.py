from hover31 import *
from pathlib import Path
from safetensors.torch import save_file
import json
H=Path(__file__).with_name('V3.1_20261217')
O=Path('E:/medicine_vla/training')/H.name
rows=json.loads((H/'data.json').read_text(encoding='utf8'))
torch.set_num_threads(3)
F=torch.load(O/'features.pt',map_location='cpu',weights_only=True)
x=torch.cat([F,torch.tensor(np.stack(list(map(inputs,rows))),dtype=torch.float32)],1)
y=torch.tensor(np.stack([np.r_[np.subtract(r['label'],r['scene']['top']),r['pitch']] for r in rows]),dtype=torch.float32)
b=x[:,-1].bool()
train=torch.tensor([r['split']=='train' for r in rows])
train &= ~b | (y[:,:2].norm(dim=1)<=5)
net=nn.ModuleList()
for seed in range(8):
    torch.manual_seed(314+seed)
    m=Action()
    m.mu.copy_(x[train].mean(0))
    m.sd.copy_(x[train].std(0).clamp(min=1e-5))
    for i in range(2):m.bias[i]=y[train&(b==bool(i))].median(0).values
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.05)
    for step in range([50,90,150,250][seed%4]):
        m.train()
        sample=train.nonzero().flatten()[torch.randint(int(train.sum()),(48,))]
        batch=x[sample].clone()
        answer=y[sample].clone()
        noise=torch.randn(len(batch),3)*torch.tensor([1.,.5,2.5])
        noise[b[sample]]*=.1
        batch[:,5771:5774]+=noise
        batch[:,5774:5777]+=noise
        answer[:,:3]-=noise
        batch[:,5777:5781]+=torch.randn(len(batch),4)*4
        batch[:,:5771]=torch.where(torch.rand(len(batch),1)<.25,m.mu[:5771],batch[:,:5771])
        pred=m(batch)
        loss=nn.functional.smooth_l1_loss(pred,answer,beta=1.)
        opt.zero_grad();loss.backward();opt.step()
    net.append(m.eval())
save_file(net.state_dict(),O/'ensemble.safetensors')
with torch.no_grad():
    a=torch.stack([m(x) for m in net]).mean(0)
    z=x.clone();z[:,:5771]=m.mu[:5771]
    blank=torch.stack([m(z) for m in net]).mean(0)
    for i,r in enumerate(rows):
        r['action']=a[i].tolist()
        r['eligible']=bool(train[i])
        r['blank']=blank[i].tolist()
(H/'ensemble.json').write_text(json.dumps(dict(rows=rows),ensure_ascii=False,indent=1),encoding='utf8')
