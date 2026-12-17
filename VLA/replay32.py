"""One-step comparison using the same observed joint errors, without hardware."""
from pathlib import Path
import json,sys
import numpy as np
from unittest.mock import Mock
from motion32 import predict_z
H=Path(__file__).with_name('V3.2_20261217')
C=H.parents[1]/'k210_camera'
sys.path.insert(0,str(C))
from vla_v11_trial import Trial
from grasp_medicine import motion_for_box
from bottle_grasp_policy import tcp_board,plan_to

w=json.loads((Path('E:/medicine_vla/training')/H.name/'motion.json').read_text())
def trial(r,version):
    cfg=dict(arm_url='',vla_version=version,vla_raw=True,motion_profile=str(C/'grasp_motion_fixed_placement_trial.json'),
             fallback_motion_profile=str(C/'grasp_motion_far_placement_trial.json'))
    t=Trial(cfg,None,r['instruction'],preview=True,worker_factory=lambda _:Mock())
    t.support=r['support_z_cm']
    t.save=Mock()
    return t

def simulate(t,f,orig,new,next_frame):
    joints=f['after']['joint_median']
    def height(j):return round(float((t.pose(j)[0][2]-t.support)*10),3)
    err={k:next_frame['after']['joint_median'][k]-orig[k] for k in orig}
    return dict(zero=height({**joints,**new}),same=height({**joints,**{k:v+err[k] for k,v in new.items()}}))

results=[]
for path in sorted((C/'controller_results').glob('*pipeline.json')):
    r=json.loads(path.read_text(encoding='utf8'))
    if r.get('vla_version')!='3.1' or not r.get('support_z_cm'):continue
    frames=[f for f in r['observations'] if f['stage']=='near']
    if not frames or '20261217' not in frames[0]['image']:continue
    for i,(f,n) in enumerate(zip(frames,frames[1:])):
        rec=dict(run=path.name[:6],i=i,h=f['tcp_estimate']['height_mm'],actual=n['tcp_estimate']['height_mm'])
        results.append(rec)
        for version in ('3.1','3.2'):
            t=trial(r,version)
            s=f['after']
            if r.get('bottle'):
                rec['kind']='bottle'
                board=np.diag([1.,-1.,-1.,1.]);board[2,3]=t.support
                j=s['joint_median']
                point=tcp_board(j,t.model,t.offset,board)
                d=np.array(f['requested_mm'])
                if version=='3.2' and d[2]<0:d[2]*=w['bottle']
                plan=plan_to(point+d*[.1,-.1,-.1],j,t.model,t.offset,t.limits(s),board,1.)
                end=plan['segments'][-1]
                if version=='3.1':orig=end
            else:
                rec['kind']='box'
                t.box_top=np.array(r['boardless_scene']['top'])/10
                t.scene=r['boardless_scene']
                start=[x for x in r['observations'] if x['stage']!='near'][-1]['after']
                t.hover_paths(np.array(r['hover_xyz_mm_pitch_deg']),start,r['target'])
                region=motion_for_box(t.motion,{'geometry':{'assumed_box_dimensions_cm':r['target']['dimensions_cm']}})['grasp_region']
                pos=[k for k,c in enumerate(r['commands']) if c['purpose']=='near_correction'][i]
                t.report['commands']=r['commands'][:pos]
                a=dict(f['proposal']);d=list(a['delta_mm'])
                if version=='3.2':
                    a['original_delta_mm']=a['delta_mm']
                    d[2]=predict_z(w,a['height_mm'],a['target_height_mm'],d[2])
                    a['delta_mm']=d
                end=t.near_motion(s,a,region)['targets']
                orig=f['motion_preview']['targets']
            rec[version]=dict(dz=float(d[2]),**simulate(t,f,orig,end,n))
        print('STEP',rec)
(H/'replay.json').write_text(json.dumps(results,indent=2))
