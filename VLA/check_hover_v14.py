"""Replay hover IK, including clearance and servo quantization. No hardware."""
from pathlib import Path
import sys,json
import numpy as np
base=Path(__file__).resolve().parent
cam=base.parent/'k210_camera'
sys.path.insert(0,str(cam))
from vla_v11_trial import Trial
from grasp_medicine import medicine_by_id
from vla_versions import HOVER_DIR,NEAR_DIR
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
cfg=read(cam/'controller_pc_fixed_placement_trial.json')
for key in ('motion_profile','fallback_motion_profile'):
    cfg[key]=str(cam/cfg[key])
cfg.update(vla_version='1.4',arm_url='offline')
def forbidden(*args):
    raise AssertionError('No I/O allowed')
out=[]
for group in ('test','live_replay'):
    for r in read(base/HOVER_DIR/'evaluation.json')[group]['rows']:
        src=read(r['source'])
        state=(src['observations'][0] if group=='live_replay' else read(src['source']))['after']
        t=Trial(cfg,None,'请抓取阿昔洛韦乳膏',preview=True,worker_factory=lambda _:None,reader=forbidden,sender=forbidden)
        t.box_top=np.array(r['top'])/10
        t.up=np.array(r['up'])
        item=dict(source=r['source'],group=group)
        try:
            paths=t.hover_paths(np.array(r['new']),state,medicine_by_id(r['target']))
            q={**state['joint_median'],**paths[-1]}
            xyz,_=t.pose(q)
            diff=xyz*10-r['reference']
            item.update(error_mm=float(np.linalg.norm(diff)),gap_mm=float((xyz*10-r['top'])@t.up))
        except ValueError as ex:
            item.update(error=str(ex))
        out.append(item)
    vals=[a['error_mm'] for a in out if a['group']==group and 'error_mm' in a]
    print(group,len(vals),np.mean(vals),max(vals,default=None),sum(v<=5 for v in vals))
(base/NEAR_DIR/'hover_plans.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
