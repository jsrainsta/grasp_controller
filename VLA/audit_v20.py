"""Read-only score calculation from saved replay files. No torch required."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
p=Path(__file__).with_name('V2.0_20261212')
def read(key):return json.loads((p/(key+'.json')).read_text(encoding='utf-8-sig'))
a=read('local')['rows']
b=read('worker')
assert [r['image'] for r in a]==[r['image'] for r in b]
seen={}
for r in read('samples'):
    for key in r['ids']:
        assert seen.setdefault(key,r['split'])==r['split']
for name in ['worker','rephrase','shuffle','no_expert']:
    c=[r['new'] for r in b] if name=='worker' else read(name)
    assert len(a)==len(c)
    print(name,len(c),sum(['align','descend','close_check','review'][r['phase']]==x['phase'] for r,x in zip(a,c)),
          np.mean([np.linalg.norm(np.subtract(r['label'],x['delta_mm'])) for r,x in zip(a,c)]),
          sum(r['new']['phase']!=x['phase'] for r,x in zip(b,c)))
def proj(x,r):
    d=np.array(x['delta_mm']);z=np.array(r['up']);v=z*(z@d)
    return {'align':d-v,'descend':v,'close_check':0*d,'review':0*d}[x['phase']]
print('phase only',np.mean([np.linalg.norm(proj(x['new'],r)-r['label']) for x,r in zip(b,a)]))
print(Counter((r['phase'],x['new']['phase']) for r,x in zip(a,b)))
for mode,result in read('replay').items():
    group=[r for r in result['rows'] if r.get('multi')]
    print(mode,result['scores']['select'],sum(r['hit'] for r in group))
    if mode!='shuffle':print('both',sum(all(r['hit'] for r in group if r['image']==k) for k in set(r['image'] for r in group)))
s={r['image'] for r in read('../V1.4_near_20261212/evaluation')['replay']}
for k in ('old','new'):
    for f,l in [('remaining_mm','remaining'),('delta_mm','label')]:
        e=np.array([np.subtract(x[k][f],r[l]) for r,x in zip(a,b) if r['image'] in s])
        print(k,f,len(e),np.mean(np.linalg.norm(e,axis=1)),np.mean(abs(e),0))
