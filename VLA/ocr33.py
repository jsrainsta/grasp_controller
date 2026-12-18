from height33 import D
from boardless21 import read,CAM
from vla_text_grounding import Grounding,box_overlap
from vla_v11_trial import supported_profile,v12_fragment_profile
import json
from vla_grounding_v115 import Grounding115
from grasp_medicine import MEDICINES,medicine_by_id
from vla_v11_trial import retry_label
import sys
partial=len(sys.argv)>1
ground=Grounding()
alt=Grounding115()
results=read(D/"ocr.json") if partial else []
for rec in read(D/'replay.json'):
    i=rec['i']
    if partial and str(i) not in sys.argv:continue
    results=[a for a in results if a["i"]!=i]
    im,f=read(D/'index.json')[i]
    r=read(CAM/'controller_results'/f)
    boxes=rec['boxes']
    req=r['instruction']
    try:
        if not any(name in req for _,name,*_ in MEDICINES):
            req='夹取'+medicine_by_id(rec['target'])['name']
            engine=alt
        else:
            engine=ground
        try:
            s=engine.select(im,req,[b['box'] for b in boxes])
        except ValueError as e:
            if not str(e).startswith(('读到了目标文字','没有在照片中确认')):raise
            s=retry_label(engine.engine,im,req,boxes)
        t=medicine_by_id(s["profile_id"]) if s.get("profile_id") else supported_profile(s,req) or v12_fragment_profile(s,boxes,req)
        ok=bool(t and t['id']==rec['target'] and any(b['profile_id']==t['id'] and box_overlap(b['box'],s['box'])>.35 for b in boxes))
        msg=s['text']
    except ValueError as e:
        ok=False;msg=str(e)
    print(i,ok,msg)
    results.append(dict(i=i,ok=ok,msg=msg))
    (D/'ocr.json').write_text(json.dumps(results))
