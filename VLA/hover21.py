from boardless21 import *
from grasp_medicine import medicine_by_id

def ray(q,box,height,level,fraction):
    a,b,c,d=box
    pt=np.array([[(a+c)*.5,b+fraction*(d-b)]],float)
    t=pose(q)@mount
    direction=t[:3,:3]@np.r_[cv2.undistortPoints(pt,K,D).reshape(2),1]
    camera=t[:3,3]*10
    depth=(level+height-camera[2])/direction[2]
    if not 60<depth<500:raise ValueError('目标平面与相机视线不符')
    return camera+depth*direction

def overview(q,box,target,level):
    cfg=read(DIR/'hover.json')
    height=10*medicine_by_id(target)['dimensions_cm'][2]
    return ray(q,box,height,level,cfg['fraction'])+cfg['offset']

def fit():
    data=read(DIR.parent/'V1.3_hover_20261211/evaluation.json')
    split={r['image']:r['split'] for r in read(DIR/'samples.json') if r['task']==1}
    rows=[]
    for key in ('train','validation','test','live_replay'):
        for r in data[key] if key=='train' else data[key]['rows']:
            src=read(r['source'])
            scene=read(src['registered_scene' if key=='live_replay' else 'source'])
            box=(scene.get('detection') or {}).get('selected')
            if not box:continue
            rows.append(dict(image=r['image'],target=r['target'],q=r.get('state') or src['observations'][0]['state'],
                      box=box['xyxy'],top=r['top'],reference=r['reference'],split=split[r['image']],group=key))
    t,v,s=[np.array([r['split']==k for r in rows]) for k in ('train','val','test')]
    h=np.array([10*medicine_by_id(r['target'])['dimensions_cm'][2] for r in rows])
    top=np.array([r['top'] for r in rows])
    level=float(np.median((top[:,2]-h)[t]))
    def calc(f,z):
        return np.stack([ray(r['q'],r['box'],a,z,f) for r,a in zip(rows,h)])
    def choice(f):
        diff=top-calc(f,level)
        offset=np.r_[np.median(diff[t,:2],0),0]
        return score(diff[v]-offset)['mean'],f,offset
    _,f,offset=min(choice(f) for f in np.arange(.38,.521,.01))
    result=dict(fraction=f,offset=offset.tolist(),level=level,counts=[int(k.sum()) for k in [t,v,s]])
    for dz in [0,-5,5,-10,10]:
        guess=calc(f,level+dz)+offset
        err=guess+[0,0,30]-np.array([r['reference'] for r in rows])
        result[str(dz)]=score(err[s])
        if dz==0:
            result['within5']=int(sum(np.linalg.norm(err[s],axis=1)<=5))
            for r,g in zip(rows,guess):r['predicted_top']=g.tolist()
    print(result)
    save('hover.json',dict(**result,rows=rows))
if __name__=='__main__':fit()
