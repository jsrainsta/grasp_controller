import json
from pathlib import Path
from cap30 import *
H=Path(__file__).with_name('V3.0_20261217')
rows=json.loads((H/'samples.json').read_text(encoding='utf8'))
scores=json.loads((H/'scores.json').read_text(encoding='utf8'))
out=[]
for b in scores['vision']:
    if 'manual' not in b:continue
    r=rows[b['i']]
    m=estimate(r['file'],r['q'],b['pred'])
    axis=(np.array(r['board'])@np.r_[r['axis'],0,1])[:3]*10
    m.update(i=b['i'],test=b['test'],axis=axis.tolist(),z_error=m['support_mm']-axis[2],px_error=np.linalg.norm(np.subtract(m['center'],b['manual'][:2])))
    print(b['i'],b['test'],np.round([m['cost'],m['z_error'],m['px_error'],*(m['top'][:2]-axis[:2])],2))
    out.append(m)
(H/'geometry.json').write_text(json.dumps(out,indent=1))
