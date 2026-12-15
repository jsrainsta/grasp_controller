from cache23 import *
from observe24 import TARGETS,ACTIONS
H=B.with_name('V2.4_20261215')
p=policy('2.4')
out=[]
for r in v1.read(H/'active.json')['rows']:
    if r['kind'] not in ('before','after'):continue
    result=p.process(dict(stage='observe',target=TARGETS[r['target']],image=r['path']),'2.4')
    boxes=p.process(dict(stage='propose',image=r['path']),'2.4')['boxes']
    out.append(dict(pair=r['pair'],split=r['split'],kind=r['kind'],expected=ACTIONS[r['label']],boxes=boxes,**result))
v1.write(H/'worker.json',out)
print(len(out),sum(r['action']==r['expected'] for r in out))
