"""Select ridge regularization by date, replay held-out commands and compare."""
import numpy as np
from train_near_v14 import v1, ROOT, OUT
from near_v14 import extra, movement, prior


def fit():
    rows=v1.read(OUT/'samples.json')
    with np.load(ROOT/'training'/OUT.name/'features.npz') as cache:
        assert list(cache['digests'])==[r['digest'] for r in rows]
        images=cache['images'].astype(float)
    side=np.stack([extra(r['state'],r['target']) for r in rows])
    for r in rows:
        scene=v1.read(v1.local(v1.read(v1.REPORTS/r['file'])['source']))
        r['top']=(10*np.array(scene['geometry']['selected']['top_center_base_cm'])).tolist()
    base=np.stack([prior(r['state'],r['top'],r['up']) for r in rows])
    y=np.stack([r['delta'] for r in rows])-base
    train,val,test=[np.array([r['split']==s for r in rows]) for s in ['train','validation','test']]
    x=np.c_[images,side]
    mean=x[train].mean(0)
    x-=mean
    bias=y[train].mean(0)
    trials=[]
    blocks=[x[:,:images.shape[1]],x[:,images.shape[1]:]]
    scales=[np.sqrt((b[train]**2).sum()/train.sum()) for b in blocks]
    kernels=[(b@b[train].T)/scale**2 for b,scale in zip(blocks,scales)]
    def stats(d):
        return dict(mean=float(np.linalg.norm(d,axis=1).mean()),axes=np.abs(d).mean(0).tolist(),
                    p90=float(np.percentile(np.linalg.norm(d,axis=1),90)))
    for ratio in (.01,.1,1,10,100):
        k=kernels[0]+ratio*kernels[1]
        for penalty in (.001,.01,.1,1,10):
            dual=np.linalg.solve(k[train]+penalty*np.eye(train.sum()),y[train]-bias)
            score=stats(k[val]@dual+bias-y[val])
            trials.append((score['mean'],ratio,penalty,dual,score))
    _,ratio,penalty,dual,_=min(trials,key=lambda t:t[0])
    coef=np.vstack([b[train].T@dual * a/scale**2 for b,a,scale in zip(blocks,(1,ratio),scales)])
    pred=x@coef+bias
    # Estimate vertical command/response from separate training logs only.
    pairs=[]
    for file in sorted(set(r['file'] for r in rows if r['split']=='train')):
        report=v1.read(v1.REPORTS/file)
        obs=report['observations']
        for cmd in report['commands']:
            start=cmd.get('start_joint_positions')
            plan=(cmd.get('preview') or {}).get('coordinate_plan',{}).get('predicted_delta_cm')
            if not start or not plan or plan[2]>-.25: continue
            matches=[(a,b) for a,b in zip(obs,obs[1:]) if (a.get('after') or {}).get('joint_median')==start
                     and a.get('visual') and b.get('visual')]
            if len(matches)!=1: continue
            a,b=matches[0]
            actual=10*(b['visual']['tcp_base_cm'][2]-a['visual']['tcp_base_cm'][2])
            pairs.append([plan[2]*10,actual])
    pairs=np.asarray(pairs)
    gain=np.array([1.,1.,np.clip(np.median(pairs[:,0]/np.minimum(-.01,pairs[:,1])),.4,1.)])
    np.savez(OUT/'near.npz',mean=mean,coef=coef,bias=bias,gain=gain)
    print('selected',ratio,penalty,'pairs',len(pairs),gain)
    result=dict(ratio=ratio,penalty=penalty,pairs=pairs.tolist(),gain=gain.tolist(),
                search=[dict(ratio=t[1],penalty=t[2],validation=t[4]) for t in trials])
    for s,mask in zip(('train','validation','test'),(train,val,test)):
        result[s]=dict(corrected=stats(pred[mask]-y[mask]),prior=stats(y[mask]))
        print(s,result[s])
    replay=[]
    for i in np.where(test)[0]:
        r=rows[i]
        distance=pred[i]+base[i]
        replay.append(dict(**r,pred=distance.tolist(),new=movement(distance,gain).tolist()))
    result['replay']=replay
    v1.write(OUT/'evaluation.json',result)


if __name__=='__main__':
    fit()
