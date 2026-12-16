from measure_support import *
from pathlib import Path
import json,base64,collections
V=Path(__file__).resolve().parent
read=lambda name:json.loads((V/name).read_text(encoding='utf8'))
old={r['image']:r for r in read('support_replay.json')}
recent={r['image']:r for r in read('height_recent.json')}
repeat=read('height_round2.json')
assert all(old[r['image']]['level']==r['level'] for r in repeat)
def render(r):
    if not r:return None
    if 'level' not in r:return dict(no=True)
    pts=face_corners(medicine_by_id(r['target'])['dimensions_cm'])*10
    t=pose(r['state'])@mount
    a,b,_=r['axis']
    pts=pts@np.array([[a,b,0],[-b,a,0],[0,0,1]])
    pts[:,2]=pts[:,:2]@[-.015,-.022]
    pts+=r['top']
    pts[:,2]-=r['level']-r['raw_level_mm']
    pc=(pts-t[:3,3]*10)@t[:3,:3]
    xy=cv2.projectPoints(pc,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    return dict(poly=' '.join(f'{x:.1f},{y:.1f}' for x,y in xy),z=r['level'],err=r.get('difference_mm'),box=r['box'],ok=r.get('accepted'),cost=r['cost'])
items=[]
for f in sorted(set(old)|set(recent)):
    x=old.get(f)
    y=recent.get(f)
    ref=(y or x).get('reference')
    stage=y['stage'] if y else 'old'
    items.append(dict(name=Path(f).name,stage=stage,one=render(x),two=render(y),ref=ref,source=(y or x).get('source','board'),target=(y or x).get('target',''),image='data:image/jpeg;base64,'+base64.b64encode(Path(f).read_bytes()).decode()))
print('unique',len(items))
for key,rows in [('all',list(old.values())),('manual',list(old.values())[113:]),('paired',[recent[f] for f in list(old)[113:]]),('extended',list(recent.values()))]:
    good=[r for r in rows if r.get('accepted')]
    scored=[r for r in rows if 'difference_mm' in r]
    print(key,len(rows),len(scored),len(good),np.mean([abs(r['difference_mm']) for r in scored]),np.mean([abs(r['difference_mm']) for r in good]))
(V/'两轮测高图册.html').write_text((V/'height_template.html').read_text(encoding='utf8').replace('/*DATA*/',json.dumps(items,ensure_ascii=False)),encoding='utf8')
