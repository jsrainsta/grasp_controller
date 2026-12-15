from cache231 import *
from train_first_frame_v12 import Dense,annotations,decode
from safetensors.torch import load_file,save_file
from torch import nn
torch.manual_seed(231)
torch.set_num_threads(2)
data=v1.read(DOC/'data.json')
rows=data['rows']
grid=torch.load(OUT/'grid.pt',weights_only=True,map_location='cuda')
import sys
mixed='--mix' in sys.argv
if mixed:
    data['aug'].extend(v1.read(DOC/'mix.json'))
    grid=torch.cat([grid,torch.load(OUT/'mix.pt',weights_only=True,map_location='cuda')])
model=Dense(grid.shape[1]).cuda()
base=load_file(D/'box.safetensors')
model.load_state_dict(base)

def evaluate(ids,detail=False):
    with torch.no_grad():
        scores,boxes=decode(model(grid[ids]),relative=True)
    groups={}
    details=[]
    for i,k in enumerate(ids):
        r=rows[k]
        group=['all','new' if r['source']=='detect' else 'manual' if r['source']=='manual' else 'head_extra' if r['source']=='head' else 'old']
        if r['head']:group+=['head']
        multi=len(r['labels'])>1
        if multi:group+=['multi']
        fp=sum(int(scores[i,c]>=.25) for c in range(3) if str(c) not in r['labels'])
        vals=[]
        for key,ref in r['labels'].items():
            a=np.array(ref); c=int(key); b=boxes[i,c]
            edge=min(a[0],a[1],640-a[2],480-a[3])<=40
            cross=np.maximum(np.minimum(b[2:],a[2:])-np.maximum(b[:2],a[:2]),0).prod()
            iou=cross/max(np.maximum(b[2:]-b[:2],0).prod()+np.prod(a[2:]-a[:2])-cross,1)
            xy=(b[:2]+b[2:])/2
            err=np.linalg.norm(xy-(a[:2]+a[2:])/2)
            ok=scores[i,c]>=.25 and (b[:2]<b[2:]).all()
            vals.append([1,int(ok),int(ok and iou>=.5),int(ok and (a[:2]<=xy).all() and (xy<=a[2:]).all()),float(err if ok else 0),int(ok and err<=20),float(iou if ok else 0)])
            for name in ['class'+key]+(['edge'] if edge else [])+(['multi_edge'] if edge and multi else []):
                groups.setdefault(name,np.zeros(10))[:7]+=vals[-1]
        for name in group:
            t=groups.setdefault(name,np.zeros(10))
            if vals:t[:7]+=np.sum(vals,0)
            t[7:]+=[fp,1,int(bool(vals) and all(x[2] for x in vals) and fp==0)]
        if detail:details.append(dict(index=k,scores=scores[i].tolist(),boxes=boxes[i].tolist()))
    return {n:dict(n=int(a),found=int(b),iou50=int(c),inside=int(d),px=round(e/max(1,b),2),within20=int(f),iou=round(g/max(1,a),4),fp=int(h),images=int(i),exact=int(j)) for n,(a,b,c,d,e,f,g,h,i,j) in groups.items()},details

val=[i for i,r in enumerate(rows) if r['split']=='val']
test=[i for i,r in enumerate(rows) if r['split']=='test']
manual=[i for i,r in enumerate(rows) if r['source']=='manual']
train=[i for i,r in enumerate(rows) if r['split']=='train']
assert grid.shape[0]==len(rows)+len(data['aug'])
assert all('parent' not in r or r['parent'] in train for r in data['aug'])
hist=[]
best=-1e9
for lr,weight in [(0.00025,2),(0.00012,4)]:
    model.load_state_dict(base)
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    ids=train+list(range(len(rows),len(grid)))+[i for i in train if rows[i]['source']=='manual' or rows[i]['head'] or len(rows[i]['labels'])>1]*weight
    heat,l=annotations([rows[i] if i<len(rows) else data['aug'][i-len(rows)] for i in ids])
    y=torch.zeros(len(ids),3,4,8,8,device='cuda')
    for i,c,v,u,b in l:y[i,c,:,v,u]=torch.tensor(b-[(u+.5)/8,(v+.5)/8]*2,device='cuda')
    X=grid[ids]
    for epoch in range(1,41):
        for ix in torch.randperm(len(ids),device='cuda').split(48):
            h=heat[ix]
            out=model(X[ix])
            loss=nn.functional.binary_cross_entropy_with_logits(out[:,:,0],h,weight=1+19*h)+3*((out[:,:,1:]-y[ix]).square()*h[:,:,None]).sum()/h.sum().clamp_min(1)
            opt.zero_grad();loss.backward();opt.step()
        if epoch%2:continue
        m,_=evaluate(val)
        score=sum((s['iou50']+.35*s['within20']+.6*s['exact']-.7*s['fp'])/s['n']+s['iou'] for s in [m['all'],m['multi'],m['edge']])
        entry=dict(epoch=epoch,lr=lr,weight=weight,score=score,validation=m)
        hist.append(entry)
        if score>best:
            best=score;chosen=entry
            print(lr,epoch,score,m['all'])
            save_file(model.state_dict(),OUT/('mix.safetensors' if mixed else 'box.safetensors'))
    del X
result=dict(chosen=chosen,history=hist)
for tag,weights in [('v23',base),('v231',load_file(OUT/('mix.safetensors' if mixed else 'box.safetensors')))]:
    model.load_state_dict(weights)
    m,details=evaluate(test,True)
    result[tag]=dict(test=m,details=details,manual=evaluate(manual)[0]['all'])
    print(tag,m["all"])
v1.write(DOC/('mix_report.json' if mixed else 'report.json'),result)
