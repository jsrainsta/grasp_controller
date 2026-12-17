from cache23 import *
from boardless21 import tcp
from vla_v11_trial import Trial
from grasp_medicine import medicine_by_id
from search21 import hover_goal
from measure_support import measure
H=B.with_name('V3.1_20261217')
seen={x['image'] for x in v1.read(H/'data.json')}
states={}
for path in (C/'controller_results').glob('*pipeline.json'):
    for o in v1.read(path).get('observations',[]):
        if 'image' in o:states[o['image']]=o['after']
p=policy('3.1')
out=[]
for r in v1.read(H.parent/'height_recent.json'):
    if r.get('source')!='manual' or r['image'] in seen or 'box' not in r:continue
    state=states[r['image']]
    target=medicine_by_id(r['target'])
    req={k:r[k] for k in ['image','state','target','instruction','box']}
    req.update(start=tcp(r['state']).tolist(),stage='hover',measure_support=True)
    row=dict(image=r['image'],target=r['target'])
    for version in ('3.0','3.1'):
        a=p.process(req,version)
        cfg=dict(arm_url='',vla_version=version,vla_support_z_cm=r['reference']/10,motion_profile=str(C/'grasp_motion_fixed_placement_trial.json'),
                 fallback_motion_profile=str(C/'grasp_motion_far_placement_trial.json'))
        t=Trial(cfg,None,'请抓取'+target['name'],preview=True,worker_factory=lambda _:None)
        t.save=lambda:None
        t.scene=a['scene'];t.box_top=np.array(t.scene['top'])/10
        result=dict(goal=a['goal'])
        try:
            t.accept_height(dict(stage='identify',image=r['image']),state,float(t.box_top[2]-target['dimensions_cm'][2]))
            t.hover_paths(np.array(a['goal']),state,target)
            result.update(ok=True,used=t.report['hover_execution_xyz_cm'])
        except ValueError as e:result.update(ok=False,error=str(e))
        row[version]=result
    out.append(row)
v1.write(H/'recent.json',out)
print(len(out),[sum(r[k]['ok'] for r in out) for k in ['3.0','3.1']])
