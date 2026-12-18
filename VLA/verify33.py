"""Replay first images and hover locally. No device client."""
from cache23 import policy
from boardless21 import read,tcp,pose,CAM
from height33 import D
import numpy as np,json
p=policy('3.3')
idx=read(D/'index.json')
out=[]
for row in read(D/'pairs.json'):
    i=row['i']
    im,file=idx[i]
    q=row['state']
    target=['med_003','erythromycin','hydrocortisone_butyrate'][int(row['g'])]
    req=dict(image=im,stage='propose')
    boxes=p.process(req,'3.3')['boxes']
    target_box=next((b['box'] for b in boxes if b['profile_id']==target),None)
    rec=dict(i=i,boxes=boxes,target=target)
    if target_box:
        f=pose(q)
        req.update(stage='hover',state=q,box=target_box,target=target,instruction=read(CAM/'controller_results'/file)['instruction'],
                   start=[*tcp(q),float(np.degrees(np.arctan2(f[2,0],f[2,2])))])
        rec.update(p.process(req,'3.3'))
    print(i,len(boxes),rec.get('scene',{}).get('level'))
    out.append(rec)
    (D/'replay.json').write_text(json.dumps(out))
