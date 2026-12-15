from cache23 import *
from boardless21 import tcp
from policy23 import closure,inputs
from torch import nn
torch.set_num_threads(2)
rows=v1.read(B/'near.json')
old={r['digest']:r for r in v1.read(B.parent/'V1.4_near_20261212/samples.json')}
for r in rows:
    z=19 if r['target']=='hydrocortisone_butyrate' else 20
    if 'support' in r:
        h=float(tcp(r['state'])[2]-10*r['support'])
        r['split']='live' if r['episode'] in [55,77,82,109,68,99] else 'train'
        r['close']=int(10<=h<=z+2.5)
    else:
        h=old[r['ids'][0]]['height']
        r['close']=int(r['phase']==2)
    r.update(h=h,z=z)
x=torch.tensor([inputs(r['features'],r['h'],r['z']) for r in rows],dtype=torch.float32)
y=torch.tensor([r['close'] for r in rows]).float()
base=x[:,3:7].argmax(1)==2
def stats(mask,p):
    return [int((mask & a).sum()) for a in (y.bool(),p & y.bool(),~y.bool(),p & ~y.bool())]
masks={s:torch.tensor([r['split']==s for r in rows]) for s in ['train','val','test','live']}
best=None
from shutil import copyfile
for f in (D/'close.safetensors',B/'closure.json'):
    if f.exists() and not f.with_suffix('.first'+f.suffix).exists():
        copyfile(f,f.with_suffix('.first'+f.suffix))
train_x=x[masks['train']]
train_y=y[masks['train']]
examples=[]
for r in rows:
    if r['split']=='train' and (r['close'] or 'support' in r):
        for h in [4,7,9,9.8,10.5,12,15,18,20,21,22,23,24,26,30]:
            examples.append((inputs(r['features'],h,r['z']),float(10<=h<=r['z']+2.5)))
xx=torch.tensor([e[0] for e in examples]).float()
yy=torch.tensor([e[1] for e in examples])
for seed in range(5):
    torch.manual_seed(230+seed)
    model=closure()
    opt=torch.optim.AdamW(model.parameters(),lr=.008)
    tr=masks['train']
    for i in range(450):
        logits=model(train_x).flatten()
        loss=nn.functional.binary_cross_entropy_with_logits(logits,train_y,pos_weight=torch.tensor(4.))
        loss+=nn.functional.binary_cross_entropy_with_logits(model(xx).flatten(),yy)
        opt.zero_grad();loss.backward();opt.step()
        if (i+1)%10:continue
        with torch.no_grad():p=model(x).flatten().sigmoid()
        for threshold in [.4,.5,.6,.7,.8]:
            a,b,c,d=stats(masks['val'],p>=threshold)
            cost=a-b+2*d+float(loss.detach())*.01
            if best is None or cost<best[0]:
                best=(cost,seed,i+1,threshold,p)
                save_file(model.state_dict(),D/'close.safetensors')
_,seed,epochs,threshold,p=best
report=dict(seed=seed,epochs=epochs,threshold=threshold,metrics={s:[stats(m,base),stats(m,p>=threshold)] for s,m in masks.items()})
print(report)
for r,v in zip(rows,p.tolist()):r['probability']=v
v1.write(B/'closure_rows.json',rows)
v1.write(B/'closure.json',report)
v1.write(D/'closure.json',report)
for r in rows:
    if r['split']=='live':print(r['episode'],round(r['h'],1),round(r['probability'],3))
