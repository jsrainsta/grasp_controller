from bottle30 import *
import sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]/"k210_camera"))
from pathlib import Path
import json
from safetensors.torch import save_file
O=Path('E:/medicine_vla/training/V3.0_20261217')
H=Path(__file__).with_name(O.name)
rows=json.loads((H/'samples.json').read_text(encoding='utf8'))
torch.manual_seed(30)
torch.set_num_threads(3)
g=torch.load(O/'grid.pt',map_location='cpu',weights_only=True)
words,L=torch.load(O/'lang.pt',map_location='cpu',weights_only=True)
Y=torch.tensor([b for a,b in words]).float()*2-1
L=language(L)
W=L[:-10].T@torch.linalg.solve(L[:-10]@L[:-10].T+.01*torch.eye(len(L)-10),Y[:-10])
lang=(L[-10:]@W).tolist()
print(lang)
caps=json.loads((H/'caps.json').read_text(encoding='utf8'))
lookup={r['file']:np.array(caps[Path(r['file']).name]) for r in rows if r['kind']=='first' and Path(r['file']).name in caps}
target=torch.zeros(len(rows),11,8,8)
for i,r in enumerate(rows):
    if r['kind']=='near' or not r['box']:continue
    x,y,u,v=r['box']
    center=np.array([(x+u)/2,(y+v)/2])
    j,k=np.clip(np.floor(center/[80,60]).astype(int),0,7)
    a=target[i,:,k,j]
    a[:5]=torch.tensor(np.r_[1,center/[80,60]-[j+.5,k+.5],(u-x)/200,(v-y)/300])
    if r['file'] in lookup:
        c=lookup[r['file']]
        a[5:8]=torch.tensor(np.r_[(c[:2]+r.get('shift',[0,0])-center)/100,c[2]/150])
    a[8+r.get('view',0)]=1
train=torch.tensor([i for i,r in enumerate(rows) if not r['test'] and r['kind']!='near'])
x=g.cuda()
t=target.cuda()
m=vision(g.shape[1]).cuda()
opt=torch.optim.AdamW(m.parameters(),lr=.001)
for ep in range(80):
    if ep==55:opt.param_groups[0]['lr']=.00025
    for ix in train[torch.randperm(len(train))].split(32):
        o=m(x[ix])
        y=t[ix]
        mask=y[:,0].bool()
        cap=y[:,7]>0
        loss=nn.functional.binary_cross_entropy_with_logits(o[:,0],y[:,0],pos_weight=x.new_tensor(14.))
        d=(o-y).permute(0,2,3,1)
        loss+=d[mask][:,1:5].abs().mean()*2
        if cap.any():loss+=d[cap][:,5:8].abs().mean()*2
        loss+=.4*nn.functional.cross_entropy(o[:,8:].permute(0,2,3,1)[mask],y[:,8:].permute(0,2,3,1)[mask])
        opt.zero_grad();loss.backward();opt.step()
pred=torch.cat([decode(m(b)).detach().cpu() for b in x.split(32)])
save_file(m.state_dict(),O/'vision.safetensors')
result=[]
for i,r in enumerate(rows):
    if r['kind']=='near' or ('shift' in r and not r['test']):continue
    p=pred[i].tolist()
    rec=dict(i=i,kind=r['kind'],test=r['test'],pred=p,expected=r.get('view',0),found=p[0]>=.1,positive=bool(r['box']))
    if r['box']:
        a,b,c,d=r['box'];u,v,w,h=p[1:5]
        intersection=max(0,min(c,w)-max(a,u))*max(0,min(d,h)-max(b,v))
        rec['iou']=intersection/((c-a)*(d-b)+(w-u)*(h-v)-intersection+1e-8)
    if r['file'] in lookup and 'shift' not in r:
        rec['manual']=lookup[r['file']].tolist()
        rec['error']=float(np.linalg.norm(lookup[r['file']][:2]-p[5:7]))
        print(i,np.round(p,2),round(rec['error'],2))
    result.append(rec)
for k in ['phone','first','negative']:
 a=[b for b in result if b['kind']==k and b['test']]
 print(k,len(a),sum(r['positive'] for r in a),sum(r['found'] for r in a),sum(r.get('iou',0)>.5 for r in a))
# Temporal policy. Motion labels are in base axes, mm.
def pool(g):return g.mean((2,3))
near=[];past={}
for i,r in enumerate(rows):
    if r['kind']!='near':continue
    R=np.array(r['board'])[:3,:3]
    d=r['decision']
    err=R@np.r_[d['error_xy_cm'],0]*10
    tcp=(np.array(r['board'])@np.r_[r['tcp'],1])[:3]*10
    delta=R@np.array(d['delta_board_cm'])*10
    prev,actual,j=past.get(r['run'],(np.zeros(3),tcp,i))
    near.append((i,j,state_features(err[:2],d['height_cm']*10,prev,tcp-actual),np.r_[delta/10,d['ready']]))
    past[r['run']]=(delta,tcp,i)
ids,prev,F,A=zip(*near)
tr=torch.tensor([not rows[i]['test'] for i in ids])
G=pool(g)
avg=G[list(ids)][tr].mean(0)
pcs=torch.linalg.svd(G[list(ids)][tr]-avg,full_matrices=False).Vh[:6].contiguous()
Z=(G-avg)@pcs.T
scale=Z[list(ids)][tr].std(0).clamp(min=.001)
Z=Z/scale
X=torch.cat([torch.tensor(np.stack(F)).float(),Z[list(ids)]*.1,Z[list(prev)]*.1],1)
Y=torch.tensor(np.stack(A)).float()
net=action(X.shape[1])
opt=torch.optim.AdamW(net.parameters(),lr=.005)
# Synthetic states from the bottle demonstrator, not extra physical trajectories.
from bottle_grasp_policy import approach_decision
profile=json.loads((H.parents[1]/'k210_camera/bottle_omeprazole.json').read_text())
rng=np.random.default_rng(30)
aux=[]
for k in range(6000):
    h=rng.uniform(6,100) if k%2 else rng.uniform(7,34)
    xy=rng.uniform(-1,1,2)*(6 if k%3 else 18)
    # local frame x = -base y, y = -base x
    d=approach_decision([0,0,-h/10],-xy[::-1]/10,profile)
    dy,dx,dz=d['delta_board_cm']
    aux.append((state_features(xy,h,rng.uniform(-12,12,3),rng.uniform(-15,15,3)),[-dx,-dy,-dz,d['ready']]))
U=torch.cat([torch.tensor(np.stack([a for a,b in aux])).float(),torch.randn(len(aux),12)*.15],1)
V=torch.tensor([b for a,b in aux]).float()
for ep in range(2200):
    ids2=torch.randint(len(U),(192,))
    b=torch.cat([X[tr],U[ids2]])
    y=torch.cat([Y[tr],V[ids2]])
    a=net(b)
    loss=(a[:,:3]-y[:,:3]).abs().mean()+.12*nn.functional.binary_cross_entropy_with_logits(a[:,3],y[:,3],pos_weight=torch.tensor(2.))
    opt.zero_grad();loss.backward();opt.step()
out=net(X).detach()
out[:,3]=out[:,3].sigmoid()
print('test near',torch.mean(abs(out[~tr]-Y[~tr]),0),torch.stack([out[~tr,3],Y[~tr,3]],1))
save_file(net.state_dict(),O/'near.safetensors')
save_file(dict(avg=avg,pcs=pcs,scale=scale,language=W.contiguous()),O/'features.safetensors')
(H/'scores.json').write_text(json.dumps(dict(vision=result,language=list(zip(words[-10:],lang)),near=[dict(i=i,expected=y.tolist(),pred=a.tolist(),test=not bool(t)) for i,y,a,t in zip(ids,Y,out,tr)]),ensure_ascii=False,indent=1),encoding='utf8')
