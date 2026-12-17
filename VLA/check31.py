"""Compare model output, planner and historical readback without any robot connection."""
from boardless21 import *
from vla_v11_trial import Trial
from grasp_medicine import medicine_by_id
from search21 import hover_goal
from unittest.mock import Mock
from contextlib import redirect_stdout
from io import StringIO
H=DIR.with_name('V3.1_20261217')
out=[]
verified={r["i"]:r for r in read(H/"verify.json")}
def norm(a,b):return float(np.linalg.norm(np.subtract(a,b)))
for i,r in enumerate(read(H/'ensemble.json')['rows']):
    if r['split']!='test':continue
    r['action']=verified[i]['action']
    src=read(Path(r['source']))
    bottle='bottle' in r['target']
    top=np.array(r['scene']['top'])
    cfg=dict(arm_url='',vla_version='3.1',vla_support_z_cm=-4.38,motion_profile=str(CAM/'grasp_motion_fixed_placement_trial.json'),
             fallback_motion_profile=str(CAM/'grasp_motion_far_placement_trial.json'))
    t=Trial(cfg,None,'请抓取奥美拉唑肠溶胶囊',preview=True,worker_factory=Mock)
    t.save=Mock()
    t.move=Mock(side_effect=AssertionError)
    goal=np.r_[top+r['action'][:3],r['action'][3]]
    old=top+[0,0,26] if bottle else hover_goal(top)
    ref=r['label']
    result=dict(i=i,target=r['target'],old=norm(old,ref),model=norm(goal[:3],ref),without_features=norm(top+r['blank'][:3],ref),
                reference=ref,predicted=goal.tolist(),historical_readback=r['actual'],legacy=r['legacy'],
                historical_gap=norm(r['actual'],ref) if r['actual'] else None)
    if bottle:
        state=next(o['after'] for o in src['observations'] if o.get('visual'))
        a=dict(view='READY',scene=r['scene'],action31=r['action'],hover_mm=goal[:3].tolist(),pitch_deg=goal[3])
        t.worker.query=Mock(side_effect=[dict(score=1.),a])
        t.observe=Mock(return_value=(dict(stage='identify',image=r['image'],state=r['state']),state))
        result.update(axis_error=norm(goal[:2],top[:2]))
    else:
        target=medicine_by_id(r['target'])
        state=read(Path(src['source']))['after'] if r['legacy'] else src['observations'][0]['after']
        t.scene=r['scene'];t.box_top=top/10
        t.reference_z=r['reference_top'][2]/10-target['dimensions_cm'][2]
    try:
        with redirect_stdout(StringIO()):
            if bottle:t.run(None)
            else:
                t.accept_height(dict(stage='identify',image=r['image']),state,float(top[2]/10-target['dimensions_cm'][2]))
                t.hover_paths(goal,state,target)
        xyz=np.array(t.report['hover_execution_xyz_cm'])*10
        result.update(planned=norm(xyz,ref),adjustment=norm(xyz,goal[:3]),used=xyz.tolist(),pitch=t.report['planned_pitch_deg'])
    except (ValueError,RuntimeError) as e:result.update(error=str(e))
    out.append(result)
(H/'check.json').write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding='utf8')
for group in [out[:-3],[r for r in out[:-3] if 'planned' in r],out[-3:]]:
    print(len(group))
    for key in ['old','model','without_features','planned','historical_gap','axis_error']:
        v=[r[key] for r in group if r.get(key)!=None and (key!='historical_gap' or r['legacy'])]
        if v:print(key,len(v),np.round([np.mean(v),np.median(v),max(v)],2),sum(x<=5 for x in v))
print([(r['i'],r['error']) for r in out if 'error' in r])
