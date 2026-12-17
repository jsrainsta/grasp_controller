from bottle30 import vision,decode,torch,nn,np
from pathlib import Path
from safetensors.torch import save_file,load_file
import json
torch.manual_seed(32)
torch.set_num_threads(3)
H=Path(__file__).with_name('V3.2_20261217')
old=H.with_name('V3.0_20261217')
O=Path('E:/medicine_vla/training')/H.name
def read(p):return json.loads(p.read_text(encoding='utf8'))
rows=read(old/'samples.json')+read(H/'extra.json')
caps=read(old/'caps.json')
lookup={r['file']:np.array(caps[Path(r['file']).name]) for r in rows if Path(r['file']).name in caps}
g=torch.cat([torch.load(f,map_location='cpu',weights_only=True) for f in [O.parent/old.name/'grid.pt',O/'extra.pt']])
for r in rows:
    r.setdefault('kind','today')
    r.setdefault('box',None)
target=torch.zeros(len(rows),11,8,8)
for i,r in enumerate(rows):
    if r['kind']=='near' or not r['box']:continue
    x,y,u,v=r['box']
    center=np.array([(x+u)/2,(y+v)/2])
    j,k=np.clip(np.floor(center/[80,60]).astype(int),0,7)
    a=target[i,:,k,j]
    a[:5]=torch.tensor(np.r_[1,center/[80,60]-[j+.5,k+.5],(u-x)/200,(v-y)/300])
    if 'cap' in r: a[5:8]=torch.tensor(np.r_[(np.array(r['cap'][:2])-center)/100,r['cap'][2]/150])
    elif r['file'] in lookup:
        c=lookup[r['file']]
        a[5:8]=torch.tensor(np.r_[(c[:2]+r.get('shift',[0,0])-center)/100,c[2]/150])
    a[8+r.get('view',0)]=1
train=torch.tensor([i for i,r in enumerate(rows) if not r['test'] and r['kind']!='near'])
x=g.cuda()
t=target.cuda()
m=vision(g.shape[1]).cuda()
m.load_state_dict(load_file(O.parent/old.name/'vision.safetensors'))
opt=torch.optim.AdamW(m.parameters(),lr=.00025)
def evaluate(tag):
    with torch.no_grad():
        pred=torch.cat([decode(m(b)).cpu() for b in x.split(32)])
    out={}
    for i,r in enumerate(rows):
        if not r['test'] or r['kind']=='near':continue
        p=pred[i].tolist()
        key=r['kind']+str(r.get('view',0)) if r['box'] else 'negative'
        if r['kind']=='today':
            if 'warp' not in r:continue
            key='shift'+str(r['view'])
        ok=p[0]>=.1 and p[-1]==r.get('view',0) if r['box'] else p[0]<.1
        out.setdefault(key,[]).append(int(ok))
    print(tag,{k:(sum(v),len(v)) for k,v in out.items()})
    (H/(tag+'.json')).write_text(json.dumps({str(i):p.tolist() for i,p in enumerate(pred) if rows[i]['test']}))
evaluate('before')
for ep in range(28):
    if ep==19:opt.param_groups[0]['lr']=.00006
    for ix in train[torch.randperm(len(train))].split(32):
        o=m(x[ix])
        y=t[ix]
        mask=y[:,0].bool()
        cap=y[:,7]>0
        loss=nn.functional.binary_cross_entropy_with_logits(o[:,0],y[:,0],pos_weight=x.new_tensor(14.))
        d=(o-y).permute(0,2,3,1)
        loss+=d[mask][:,1:5].abs().mean()*2 if mask.any() else 0
        if cap.any():loss+=d[cap][:,5:8].abs().mean()*2
        loss+=.4*nn.functional.cross_entropy(o[:,8:].permute(0,2,3,1)[mask],y[:,8:].permute(0,2,3,1)[mask])
        opt.zero_grad();loss.backward();opt.step()

    if ep in (3,9,18,27):
        evaluate('epoch'+str(ep+1))
        save_file(m.state_dict(),O/('vision'+str(ep+1)+'.safetensors'))
