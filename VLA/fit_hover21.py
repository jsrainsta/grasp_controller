from hover21 import *
def inputs(q,box,target,level):
    x,y,u,v=box
    length,width,h=medicine_by_id(target)['dimensions_cm']
    base=ray(q,box,10*h,level,.46)
    return base,np.r_[1,((u+x)/2-320)/100,((v+y)/2-230)/80,(u-x)/width/10-1,(v-y)/length/10-1,(np.array(q[2:])-np.array([156,145,416,498]))/20]
def predict(q,box,target,level):
    b,x=inputs(q,box,target,level)
    return b+x@np.array(read(DIR/'overview.json')['coef'])
def fit2():
    boxes=read(DIR/'boxes.json')
    data=read(DIR.parent/'V1.3_hover_20261211/evaluation.json')
    ref={r['image']:r for k in ('train','test','validation','live_replay') for r in (data[k] if k=='train' else data[k]['rows'])}
    items=[];missing=[]
    for r in read(DIR/'samples.json'):
        if r['task']!=1:continue
        box=next((b['box'] for b in boxes[r['image']] if b['profile_id']==r['target']),None)
        if box is None:
            missing.append([r['image'],r['split']]);continue
        items.append(dict(**r,box=box,top=ref[r['image']]['top']))
    t,v,s=[np.array([r['split']==k for r in items]) for k in ['train','val','test']]
    level=np.median([r['top'][2]-10*medicine_by_id(r['target'])['dimensions_cm'][2] for r in items if r['split']=='train'])
    y=np.array([r['label'] for r in items])
    def get(d):
        b,x=zip(*(inputs(r['state'],r['box'],r['target'],level+d) for r in items))
        return np.array(b),np.stack(x)
    b,x=get(0)
    def fit(l):
        return np.linalg.solve(x[t].T@x[t]+l*np.diag([0]+[1]*8),x[t].T@(y[t]-b[t]))
    choices=[fit(l) for l in [.01,.1,1,10,100]]
    w=min(choices,key=lambda c:score((b+x@c-y)[v])['mean'])
    results=dict(level=level,coef=w.tolist(),counts=[int(i.sum()) for i in (t,v,s)],missing=missing)
    for d in (0,5,-5,10,-10):
        b,x=get(d)
        err=b+x@w-y
        results[str(d)]=score(err[s])
        if d==0:
            results['within5']=int(sum(np.linalg.norm(err[s],axis=1)<=5))
            for r,g in zip(items,b+x@w):r['pred']=g.tolist()
    print({k:v for k,v in results.items() if k not in ('coef','missing')},len(missing))
    save('overview.json',dict(**results,items=items))
if __name__=='__main__':fit2()
