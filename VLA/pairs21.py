from boardless21 import *
from vla_label21 import label_match,consistent
if __name__=='__main__':
    boxes=read(DIR/'boxes.json')
    rows=[]
    closure={r['image']:r for r in read(DIR/'closure.json')}
    for r in read(DIR/'near_data.json'):
        if r['image'] not in closure:continue
        s=read(read(CAM/'vision_grasp_results'/r['episode'])['source'])
        candidates=[a for a in boxes.get(s['image'],[]) if a['profile_id']==r['target']]
        box=candidates[0]['box'] if candidates else s['detection']['selected']['xyxy']
        for a in [dict(target=r['target'],image=s['image'],box=box)]+[a for a in read(DIR/'spread.json') if a['target']!=r['target'] and a['split']=='test']:
            m=label_match(a['image'],a['box'],r['image'])
            rows.append(dict(first=a['image'],near=r['image'],same=a['target']==r['target'],matched=consistent(m),detail=m))
    save('pairs.json',rows)
    for same in [True,False]:
        k=[r for r in rows if r['same']==same]
        print(same,len(k),sum(r['matched'] for r in k))
