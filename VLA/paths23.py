from plan21 import *
from vla_label21 import label_match,consistent
from grasp_medicine import MEDICINES
D=DIR.parent/'V2.3_20261215'
ps=read(D/'proposals.json')
shots={r['observations'][0].get('image'):r for f in (CAM/'controller_results').glob('*pipeline.json')
       if (r:=read(f)).get('observations')}
plans=[]
for path,boxes in ps.items():
    r=shots[path]
    first=r['observations'][0]
    key=next((k for k,n,*_ in MEDICINES if n in r['instruction']),'erythromycin')
    b=next(b['box'] for b in boxes if b['profile_id']==key)
    cfg=dict(arm_url='',vla_version='2.3',vla_support_z_cm=-4.38,motion_profile=str(CAM/'grasp_motion_fixed_placement_trial.json'),
        fallback_motion_profile=str(CAM/'grasp_motion_far_placement_trial.json'))
    tr=Trial(cfg,D/'unused.json','抓取'+medicine_by_id(key)['name'],preview=True,worker_factory=lambda cfg:None)
    tr.save=lambda:None
    a=search(path,first['state'],b,key,-43.8)
    tr.box_top=np.array(a['top'])/10
    z=-4.38+medicine_by_id(key)['dimensions_cm'][2]
    try:
        if a['cost']>1.5 or abs(tr.box_top[2]-z)>.7:raise ValueError('scene')
        tr.box_top[2]=max(tr.box_top[2],z)
        tr.hover_paths(np.r_[hover_goal(a['top']),-65.],first['before'],medicine_by_id(key))
        result='ok'
    except ValueError as e:result=str(e)
    plans.append(dict(path=path,key=key,result=result))
from collections import Counter
print(Counter((r['key'],r['result']) for r in plans))
(D/'plans.json').write_text(json.dumps(plans,ensure_ascii=False),encoding='utf8')
