from search21 import *
from vla_v11_trial import Trial
def check(rows):
    data=read(DIR.parent/'V1.3_hover_20261211/evaluation.json')
    sources={r['image']:r for k in ('train','validation','test','live_replay') for r in (data[k] if k=='train' else data[k]['rows'])}
    result=[]
    for r in rows:
        if r['split']!='test':continue
        src=read(sources[r['image']]['source'])
        state=read(src['registered_scene'] if 'registered_scene' in src else src['source'])['before']
        cfg=dict(arm_url='',motion_profile=str(CAM/'grasp_motion_fixed_placement_trial.json'),
                 fallback_motion_profile=str(CAM/'grasp_motion_far_placement_trial.json'))
        trial=Trial(cfg,DIR/'unused.json','请抓取红霉素软膏',preview=True,worker_factory=lambda config:None)
        trial.box_top=np.array(r['fit']['top'])/10
        trial.up=np.array([0.,0.,1.])
        goal=np.r_[hover_goal(trial.box_top*10),-65.]
        try:
            path=trial.hover_paths(goal,state,medicine_by_id(r['target']))
            result.append(dict(image=r['image'],steps=len(path),goal=goal.tolist()))
        except ValueError as exc:result.append(dict(image=r['image'],error=str(exc)))
    print(len(result),sum('steps' in r for r in result))
    save('plans.json',result)
    errors=[np.subtract(p['goal'][:3],r['label']) for p,r in zip(result,[r for r in rows if r['split']=='test']) if 'goal' in p]
    print(score(np.array(errors)),sum(np.linalg.norm(errors,axis=1)<5))
if __name__=='__main__':check(read(DIR/'spread.json'))
