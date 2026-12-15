from features21 import *
from vla_v11_worker import Policy
from collections import Counter
p=Policy(ROOT/'training/V1.1_first_frame_20261210_run2',ROOT/'training/V1.0_20261210_refined',ROOT/'models/latest/smolvla-medarm',ROOT/'models/smolvlm2-4cde9d2',root=ROOT,versions=('2.1',))
def query(r,stage):
    return p.process(dict(r,stage=stage,previous_state=r.get('before')),'2.1')
result=[]
for r in read(DIR/'samples.json'):
    if r['task']==4:
        before=next((o['after']['joint_median'] for path in CAM.glob('vision_grasp_results/grasp*.json') for o in read(path)['observations'] if Path(o.get('image') or o.get('visual',{}).get('image','')).name==Path(r['previous']).name),None)
        if before is None:continue
        r['before']=[before[str(i)] for i in range(1,7)]
        result.append(dict(**r,output=query(r,'verify')))
    if r['task']==3 and r['split']=='test':result.append(dict(**r,output=query(r,'lift')))
save('lift.json',result)
print(Counter((r['task'],r['split']) for r in result),flush=True)
a=[r for r in read(DIR/'near_data.json') if r['split']=='test']
out=[query(r,'near') for r in a]
save('worker.json',out)
print(max(np.linalg.norm(np.subtract(r['delta'],p['delta_mm'])) for r,p in zip(read(DIR/'guard.json')['rows'],out)),flush=True)
r=next(r for r in read(DIR/'spread.json') if r['split']=='test')
print(query(r,'hover'))

