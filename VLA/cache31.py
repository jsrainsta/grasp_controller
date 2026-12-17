from cache23 import *
from boardless21 import tcp,pose
from v20_policy import encode,context,expert
import numpy as np
from measure_support import measure
from grasp_medicine import medicine_by_id
H=B.with_name('V3.1_20261217')
O=T/H.name
H.mkdir(exist_ok=True);O.mkdir(exist_ok=True)
s=v1.read(B.parent/'V1.3_hover_20261211/evaluation.json')
ref={x['image']:x for k in ['train','validation','test','live_replay'] for x in (s[k] if k=='train' else s[k]['rows'])}
rows=[]
def add(row,q,end,after):
    row['state']=q
    row['start']=tcp(q).tolist()
    row['pitch']=float(np.degrees(np.arctan2(pose(end)[2,0],pose(end)[2,2])))
    row['actual']=tcp(after).tolist() if after else None
    row['task']=1
    rows.append(row)
def qlist(q):return [q[str(i)] for i in range(1,7)]
p=policy('3.0')
for i,r in enumerate(v1.read(B.parent/'V2.1_20261214/overview.json')['items']):
    im=r['image'];f=ref[im]['source'];src=v1.read(Path(f))
    final=src.get('final')
    q=r['state']
    if final:
        after=qlist(final['joint_median'])
        end=q[:2]+[src['waypoints'][-1][str(j)] for j in range(3,7)]
    else:
        after=next(o['state'] for o in src['observations'] if o['stage']=='hover_observation')
        end=after
    key=r['target']
    boxes=[b for b in p.process(dict(stage='propose',image=im),'3.0')['boxes'] if b['profile_id']==key]
    box=max(boxes,key=lambda b:b['score'])['box'] if boxes else r['box']
    scene=measure(im,q,box,key)
    add(dict(image=im,source=f,target=key,instruction=r['instruction'],split=r['split'],box=box,scene=scene,
             fallback=not boxes,label=r['label'],reference_top=r['top'],legacy=bool(final)),q,end,after)
    if i%20==0:print(i)
b=B.with_name('V3.0_20261217')
samples=v1.read(b/'samples.json')
for a in v1.read(b/'real.json'):
    if 'scene' not in a:continue
    r=samples[a['i']];f=C/'controller_results'/r['run'];src=v1.read(f)
    if not src.get('hover_plan'):continue
    path=src['hover_plan']['approach_paths'][-1]
    q=r['q'];end=qlist(path['end_joints'])
    after=samples[a['i']+1]
    add(dict(image=r['file'],source=str(f),target='omeprazole_bottle',instruction='请抓取奥美拉唑肠溶胶囊',
             split='test' if r['test'] else 'train',box=a['prediction'][1:5],scene=a['scene'],label=tcp(end).tolist(),
             reference_top=a['scene']['top'],legacy=True,fallback=False),q,end,after['q'] if after['kind']=='near' else None)
v1.write(H/'data.json',rows)
print('encoding',len(rows))
out=[]
with torch.inference_mode():
    for i in range(0,len(rows),5):
        pad,kv=encode(p.encoder,rows[i:i+5])
        out.append(torch.cat([context(kv,pad),expert(p.direct22.m,pad,kv)],1).cpu())
torch.save(torch.cat(out),O/'features.pt')
print('done')
