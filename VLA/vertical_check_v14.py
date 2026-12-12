"""Vertical-only sensitivity check. Does not simulate new images or joints."""
import json
from pathlib import Path
import numpy as np

folder=Path(__file__).with_name('V1.4_near_20261212')
data=json.loads((folder/'evaluation.json').read_text(encoding='utf8'))
plans=json.loads((folder/'plans.json').read_text(encoding='utf8'))
pairs=np.asarray(data['pairs'])
ratios=np.percentile(pairs[:,0]/pairs[:,1],[25,50,75])
results=[]
for r in data['replay']:
    if r['index']!=0:
        continue
    p=next(p for p in plans if p['file']==r['file'] and not p['i'])
    if p['phase']!='joint_position_and_pitch_adjustment':
        continue
    for ratio in ratios:
        h=r['height']
        # All three archived starts are 25 mm tall boxes. Second image is
        # unavailable, so assume a perfect remaining-height prediction there.
        h1=h+np.dot(p['new_delta'],r['up'])/ratio
        remaining=h1-20
        cmd=max(0,min(remaining*(.55 if remaining>21 else 1)*data['gain'][2],
                      10 if h1>35 else 5 if h1>28 else 3,(h1-13)*.4))
        h2=h1-cmd/ratio if h1>22.5 else h1
        results.append(dict(file=r['file'],ratio=ratio,h1=h1,h2=h2,inside=bool(10<=h2<=22.5)))
        print(r['file'][25:31],round(ratio,3),round(h1,1),round(h2,1))
(folder/'vertical_check.json').write_text(json.dumps(results,indent=2),encoding='utf8')
