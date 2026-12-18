from train33 import *
from height33 import combine
torch.set_num_threads(3)
old=read(D.parent/P.name/'data.json')['rows']
x=torch.load(P/'grid.pt',weights_only=True,map_location='cpu')
def pred(path):
 m=Dense(x.shape[1]).eval()
 m.load_state_dict(load_file(path))
 with torch.no_grad():
  a,b=decode(m(x[:len(old)]),relative=True)
 return [dict(scores=s.tolist(),boxes=t.tolist()) for s,t in zip(a,b)]
def score(rows,pre,post,ids):
 out=[]
 for fused in (False,True):
  n=hit=fp=0;errors=[]
  for i in ids:
   labels=rows[i]['labels']
   n+=len(labels)
   for obj in combine(pre[i],post[i] if fused else pre[i],['0','1','2']):
    k=obj['profile_id']
    if k not in labels:
     fp+=1;continue
    a,b=np.array(labels[k]),np.array(obj['box'])
    overlap=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    hit+=int(overlap/max(1,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-overlap)>=.5)
    errors.append(float(np.linalg.norm((a-b).reshape(2,2).mean(0))))
  out.append(dict(n=n,hit=hit,fp=fp,det=len(errors),error=np.mean(errors)))
 return out
v=read(D/'vision.json')
out=dict(old=score(old,pred(P/'mix.safetensors'),pred(O/'box.safetensors'),[i for i,r in enumerate(old) if r['split']=='test']),
 new=score({i:dict(labels=b) for i,b in labels.items()},v['before'],v['after'],test))
print(out)
(D/'combined.json').write_text(json.dumps(out))
