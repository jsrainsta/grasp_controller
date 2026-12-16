from replay_support import measure,medicine_by_id,cv2,ThreadPoolExecutor
from pathlib import Path
import json,collections
C=Path(__file__).resolve().parents[1]/'k210_camera'
V=C.parent/'VLA'
read=lambda f:json.loads(f.read_text(encoding='utf8'))
files=sorted((C/'vision_grasp_images').glob('2026121*/*.jpg'))
D={f.name:[] for f in files}
for p in (C/'controller_results').glob('*pipeline.json'):
 r=read(p)
 for a in r.get('observations',[])+r.get('rejected_observations',[]):
  n=Path(a.get('image','')).name
  if n in D:D[n].append((r,a))

boxes=read(V/'height_boxes2.json')
old={Path(r["image"]).name:r for r in read(V/'support_replay.json')}
def run(f):
    n=f.name
    row=dict(image=str(f),stage='unlinked',proposals=boxes[n])
    if not D[n]:return row
    r,a=D[n][0]
    row.update(stage=a['stage'],instruction=r['instruction'])
    if not a['stage'].startswith('identify'):return row
    key='hydrocortisone_butyrate' if '丁酸' in r['instruction'] else 'erythromycin' if '红' in r['instruction'] else 'med_003'
    row.update(target=key,state=a['state'])
    if n in old:row.update(reference=old[n]['reference'],source=old[n]['group'])
    elif r.get('support_z_cm') is not None:row.update(reference=r['support_z_cm']*10,source='manual')
    elif r.get('registered_scene'):
        z=read(Path(r['registered_scene']))['scene_registration']['nominal_scene_geometry']['box_top_center_base_cm'][2]
        row.update(reference=(z-medicine_by_id(key)['dimensions_cm'][2])*10,source='board')
    matches=[b for b in boxes[n] if b['profile_id']==key]
    if len(matches)!=1:return row
    box=matches[0]['box']
    row.update(box=box,**measure(str(f),a['state'],box,key))
    if 'reference' in row:
        row['difference_mm']=row['level']-row['reference']
        row['accepted']=bool(row['cost']<=1.5 and abs(row['difference_mm'])<=7)
    return row
cv2.setNumThreads(1)
with ThreadPoolExecutor(4) as pool:rows=list(pool.map(run,files))
(V/'height_recent.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1),encoding='utf8')
print(collections.Counter((r['stage'],'level' in r,'reference' in r) for r in rows))
