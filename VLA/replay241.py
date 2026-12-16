from cache23 import *
from observe24 import TARGETS,ACTIONS
H=B.with_name('V2.41_20261216')
p=policy('2.41')
out=[]
for r in v1.read(H/'report.json')['today']:
    a=p.process(dict(stage='observe',target=TARGETS[r['target']],image=r['path']),'2.41')
    scores=r['new_scores']
    out.append(dict(frame=r['frame'],agrees=a['action']==ACTIONS[scores.index(max(scores))],**a))
v1.write(H/'replay.json',out)
print(len(out),[a['frame'] for a in out if not a['agrees']])
