"""Fit a small action adapter from paired reads. Never import a device driver."""
from pathlib import Path
import json
import numpy as np

def features(height,target,z):
    return [1.,(height-target)/25,abs(z)/8,(height-target)*abs(z)/200]

def predict_z(w,height,target,z):
    if z>=0:return z
    if height<=target:return 0.
    # Estimate excess travel using the seven closest historical actions.
    examples=np.array(w['examples'])
    distance=((examples[:,0]-height)/6)**2+((examples[:,1]-z)/3)**2
    excess=float(np.median(examples[np.argsort(distance)[:7],2]))
    if target<=height+z-excess<=target+3:
        return z
    scale=float(np.dot(features(height,target,z),w['z']))
    return z*max(0.,min(1.,scale))

def train():
    home=Path(__file__).with_name('V3.2_20261217')
    out=Path('E:/medicine_vla/training')/home.name
    data=[]
    for path in sorted((home.parents[1]/'k210_camera/controller_results').glob('*pipeline.json')):
        r=json.loads(path.read_text(encoding='utf8'))
        if r.get('vla_version') not in ('2.2','2.4','3.1') or not r.get('vla_raw'):continue
        frames=[f for f in r.get('observations',[]) if f.get('stage')=='near' and 'tcp_estimate' in f]
        for a,b in zip(frames,frames[1:]):
            if 'motion_preview' not in a:continue
            z=a['proposal']['delta_mm'][2]
            h=a['tcp_estimate']['height_mm']
            target=a['proposal'].get('target_height_mm',20.)
            actual=b['tcp_estimate']['height_mm']-h
            if z>=0 or actual>=0:continue
            data.append(dict(run=path.stem,version=r['vla_version'],h=h,target=target,z=z,actual=actual))
    train=[r for r in data if r['version']!='3.1']
    x=np.array([features(r['h'],r['target'],r['z']) for r in train])
    # Model the command fraction needed to land near the intended displacement.
    y=np.array([min(1.,max(0.,(r['h']-r['target'])/-r['actual']),r['z']/r['actual']) for r in train])
    w=np.linalg.solve(x.T@x+np.diag([.05,1,1,1]),x.T@y)
    rows=json.loads((home.with_name('V3.1_20261217')/'ensemble.json').read_text(encoding='utf8'))['rows']
    pairs=[(r['action'][:2],np.subtract(r['label'],r['scene']['top'])[:2]) for r in rows
           if r['target']=='omeprazole_bottle' and r['eligible'] and r['split']=='train']
    a,b=map(np.array,zip(*pairs))
    # Fit regularised two-axis calibration with little support far from the bottle axis.
    x=np.c_[np.ones(len(a)),a]
    weights=np.linalg.solve(x.T@x+np.diag([.1,3,3]),x.T@b)
    near=[r for r in json.loads((home.with_name('V3.0_20261217')/'samples.json').read_text(encoding='utf8'))
          if r['kind']=='near' and not r['test']]
    pairs=[]
    for r,s in zip(near,near[1:]):
        if r['run']!=s['run']:continue
        dz=r['decision']['delta_board_cm'][2]*10
        moved=(s['tcp'][2]-r['tcp'][2])*10
        if dz>0 and moved>0:pairs.append([dz,moved])
    # Least-squares inverse slope from K210 bottle trajectories.
    cmd,travel=np.array(pairs).T
    bottle=float(cmd@travel/(travel@travel))
    print('bottle',len(cmd),bottle)
    print(len(train),len(data)-len(train),len(a),w,weights)
    (home/'steps.json').write_text(json.dumps(data,indent=2))
    examples=[[r['h'],r['z'],r['z']-r['actual']] for r in train]
    (out/'motion.json').write_text(json.dumps(dict(examples=examples,bottle=bottle,z=w.tolist(),xy=weights.tolist()),indent=2))
if __name__=='__main__':train()
