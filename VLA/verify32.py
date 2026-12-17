from cache23 import policy,C,Path,json,torch
from policy32 import select
import numpy as np
from vla_v11_trial import Trial
from unittest.mock import Mock
from vla_bottle30 import run_bottle
from collections import Counter
from copy import deepcopy

H=Path(__file__).with_name("V3.2_20261217")
def read(f):return json.loads(f.read_text(encoding='utf8'))
def write(f,d): (H/f).write_text(json.dumps(d,ensure_ascii=False,indent=1),encoding='utf8')
old=H.with_name('V3.0_20261217')
samples=read(old/'samples.json')+read(H/'extra.json')
pred=[read(H/(k+'.json')) for k in ('before','epoch10','epoch19')]
stats={}
for n,r in enumerate(samples):
    if not r['test'] or r.get('kind')=='near' or 'box' not in r:continue
    a,b,c=[x[str(n)] for x in pred]
    new=select(a,b,c)
    key=r.get('kind','shift')+'_'+str(r.get('view',0)) if r['box'] else 'negative'
    def ok(p):return p[0]>=.1 and p[-1]==r.get('view',0) if r['box'] else p[0]<.1
    v=stats.setdefault(key,[0,0,0,0])
    v[0]+=1;v[1]+=int(ok(a));v[2]+=int(ok(new));v[3]+=int(ok(a) and not ok(new))
print(stats)
write('views32.json',stats)
p=policy('3.2')
out=[]
cfg=dict(arm_url='',vla_version='3.2',vla_raw=True,motion_profile=str(C/'grasp_motion_fixed_placement_trial.json'),
         fallback_motion_profile=str(C/'grasp_motion_far_placement_trial.json'))
files=sorted((C/'controller_results').glob('*pipeline.json'))
for file in files:
    r=read(file)
    if r.get('vla_version')!='3.1' or not r.get('observations') or '20261217' not in r['observations'][0]['image']:continue
    f=r['observations'][0]
    t=Trial(dict(cfg,vla_support_z_cm=(r.get('height_measurement') or {}).get('reference_z_cm') or -4.38),None,r['instruction'],preview=True,worker_factory=lambda _:Mock())
    t.save=Mock()
    t.move=Mock(side_effect=AssertionError)
    t.observe=Mock(return_value=(f,f['after']))
    record=dict(run=file.stem)
    if r.get('bottle'):
        def query(stage,**kwargs):
            a=p.process(dict(stage=stage,**kwargs),'3.2')
            record['prediction']=a
            return a
        t.worker.query.side_effect=query
        try:
            run_bottle(t,None)
            record['status']=t.report['status']
        except (RuntimeError,ValueError) as e:record['status']=str(e)
        print(file.stem[:6],record['status'],record.get('prediction',{}).get('action32'))
        record['bottle_near']=[]
        for frame in r['observations'][1:]:
            if 'bottle_action' not in frame:continue
            a=frame['bottle_action']
            b=p.adapt32.near(a,'bottle_near')
            record['bottle_near'].append(dict(old=a['delta_mm'],new=b['delta_mm'],height=frame['height_mm']))
    else:
        req=dict(stage='propose',image=f['image'])
        record['same_boxes']=p.process(req,'3.1')==p.process(req,'3.2')
        if r.get('active_observation'):
            req.update(stage='observe',target=r['active_observation'][0]['target'])
            record['same_view']=p.process(req,'3.1')==p.process(req,'3.2')
        record['near']=[]
        for f in r['observations']:
            if f['stage']!='near' or 'proposal' not in f:continue
            a=f['proposal']
            req=dict(stage='near',image=f['image'],state=f['state'],instruction=r['instruction'],
                     target=r['target']['id'],height_mm=a['height_mm'],target_height_mm=a['target_height_mm'],index=len(record['near']))
            z=p.process(req,'3.2')
            record['near'].append(dict(old=a['delta_mm'],new=z['delta_mm'],phase=z['phase'],was=a['phase']))
    out.append(record)
    write('live32.json',out)
print(len(out),'done')
for tag in ('same_boxes','same_view'):
    assert all(r[tag] for r in out if tag in r)
assert all(r['status']=='hover_preview' for r in out if 'status' in r)
for r in out:
    for n in r.get('near',[]):
        assert n['was']!='ready_for_closure_check' or n['phase']==n['was']
        assert np.allclose(n['old'][:2],n['new'][:2],atol=.02)
