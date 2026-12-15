"""Shared, read-only board-free measurements. Distances in millimetres."""
import sys,json
from pathlib import Path
import numpy as np
import cv2
CAM=Path(__file__).resolve().parents[1]/'k210_camera'
sys.path.insert(0,str(CAM))
from fit_grasp_handeye import robot_frame
from sample_grasp_handeye import nominal_model
DIR=Path(__file__).with_name('V2.1_20261214')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,data):
    DIR.mkdir(exist_ok=True)
    (DIR/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
model=nominal_model()
offset=read(CAM/'calibration_boards/grasp_tcp_hover_candidate_20261105.json')['offset_tool_cm']
cal=read(CAM/'camera_calibration_results/diagnostic_20261026_58dc9618/intrinsics_candidate.json')
K,D=map(np.array,(cal['camera_matrix_px'],cal['distortion_coefficients']))
mount=np.array(next(r for r in read(CAM/'calibration_sessions/handeye_20261105_181038_fad403/handeye_candidate_review.json')['candidates'] if r['mount_hypothesis']=='pitch_tool')['T_mount_camera_cm'])
def pose(q):return robot_frame(dict(enumerate(q,1)),model,'pitch_tool')
def tcp(q):
    t=pose(q)
    return 10*(t[:3,:3]@offset+t[:3,3])
def feat(q):
    return np.r_[1,(np.asarray(q[2:])-500)/100,pose(q)[:3,:3].flatten()]
def corrected(q,coef):return tcp(q)+feat(q)@np.array(coef)
def score(x):
    x=np.abs(x)
    return dict(n=len(x),mae=x.mean(0).tolist(),p90=np.percentile(x,90,axis=0).tolist(),mean=float(np.linalg.norm(x,axis=1).mean()))
def stage1():
    records=read(DIR.parent/'V2.0_20261212/geometry.json')
    rows=[r for r in records if r['task']==2]
    src={r['digest']:r for r in read(DIR.parent/'V1.4_near_20261212/samples.json')}
    for r in rows:
        a=src[r['ids'][0]]
        v=read(CAM/'vision_grasp_results'/a['file'])['observations'][a['index']]['visual']
        r['tcp_ref']=(10*np.array(v['tcp_base_cm'])).tolist()
        r['height']=a['height']
    y=np.stack([r['tcp_ref']-tcp(r['state']) for r in rows])
    x=np.stack([feat(r['state']) for r in rows])
    t,v,s=[np.array([r['split']==k for r in rows]) for k in ['train','val','test']]
    def fit(l):
        return np.linalg.solve(x[t].T@x[t]+np.diag([0]+[l]*(x.shape[1]-1)),x[t].T@y[t])
    trials=[fit(l) for l in [.001,.01,.1,1,10,100]]+[np.eye(len(x[0]),1)@np.median(y[t],0)[None]]
    best=min(trials,key=lambda c:score(x[v]@c-y[v])['mean'])
    info=dict(raw=score(y[s]),fixed=score(y[s]-np.median(y[t],0)),corrected=score(x[s]@best-y[s]),validation=[score(x[v]@c-y[v])['mean'] for c in trials])
    print(info)
    save('pose.json',dict(**info,coef=best.tolist()))
    save('samples.json',records)
if __name__=='__main__':stage1()
