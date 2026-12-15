from pathlib import Path
import sys,json
D=Path(__file__).with_name('V2.3_20261215')
sys.path.insert(0,str(D.parents[1]/'k210_camera'))
from vla_v11_trial import Grounding,medicine_by_id,retry_label,supported_profile,v12_fragment_profile
from vla_text_grounding import box_overlap
from PIL import Image
import numpy as np
from vla_text_grounding import read_visible_text,rectangles,pick_box
g=Grounding()
data=[]
for path,ps in json.loads((D/'proposals.json').read_text()).items():
    im=Image.open(path).convert('RGB')
    lines=list(read_visible_text(g.engine,im,(0,90,270,180)))
    for p in ps:
        req='夹取'+medicine_by_id(p['profile_id'])['name']
        try:
            try:
                b,row=pick_box(req,lines,[q['box'] for q in ps],rectangles(im))
                s=dict(box=b,text=row['text'],text_confidence=row['confidence'],text_polygon=row['polygon'])
            except ValueError:
                if len(ps)!=1:raise
                s=retry_label(g.engine,path,req,ps)
            target=supported_profile(s,req) or v12_fragment_profile(s,ps,req)
            ok=bool(target and target['id']==p['profile_id'] and box_overlap(p['box'],s['box'])>.35)
        except ValueError:ok=False
        data.append(dict(path=path,id=p['profile_id'],ok=ok,lines=[l['text'] for l in lines]))
        if not ok:print(data[-1],flush=True)
(D/'ocr.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
print(len(data),sum(r['ok'] for r in data))
