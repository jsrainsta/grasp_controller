from measure_support import *
from boardless21 import read, DIR, CAM
from concurrent.futures import ThreadPoolExecutor
import json
def records():
    for r in read(DIR/'overview.json')['items']:
        yield 'board',r,r['box'],r['target'],r['top'][2]-medicine_by_id(r['target'])['dimensions_cm'][2]*10
    for f in sorted((CAM/'controller_results').glob('*pipeline.json')):
        r=read(f)
        if r.get('support_z_cm') is None or not r.get('selection'):continue
        images=[a for a in r['observations'] if a['stage'].startswith('identify')]
        if not images or not any(k in images[-1]['image'] for k in ['20261215','20261216']):continue
        yield 'manual',images[-1],r['selection']['box'],r['target']['id'],10*r['support_z_cm']
def run(args):
    group,a,box,target,ref=args
    result=measure(a['image'],a['state'],box,target)
    return dict(group=group,image=a['image'],target=target,box=box,state=a['state'],reference=ref,**result)
if __name__=='__main__':
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(run,records()))
    split={r['image']:r['split'] for r in read(DIR/'overview.json')['items']}
    for r in rows:
        r['split']=split.get(r['image'],'recent')
        r['difference_mm']=r['level']-r['reference']
        r['accepted']=r['cost']<=1.5 and bool(abs(r['difference_mm'])<=7)
    print('training bias',np.median([r['raw_level_mm']-r['reference'] for r in rows if r['split']=='train']))
    (DIR.parent/'support_replay.json').write_text(json.dumps(rows,indent=1),encoding='utf8')
    print(len(rows))