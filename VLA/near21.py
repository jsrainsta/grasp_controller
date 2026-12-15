from search21 import *
from features21 import OUT,torch,extract
from collections import Counter
def prepare():
    rows=[r for r in read(DIR/'samples.json') if r['task']==2]
    frames={r['image']:r['fit'] for r in read(DIR/'spread.json')}
    for r in rows:
        s=read(read(CAM/'vision_grasp_results'/r['episode'])['source'])
        image=s['image']
        if image not in frames:
            det=(s.get('detection') or {}).get('selected')
            if not det:continue
            q=[s['before']['joint_median'][str(i)] for i in range(1,7)]
            frames[image]=search(image,q,det['xyxy'],r['target'],read(DIR/'overview.json')['level'])
        r['scene']=frames[image]
    save('near_data.json',[r for r in rows if 'scene' in r])
def feature(q,scene):
    a,b,_=scene['axis']
    frame=np.array([[a,b,0],[-b,a,0],[0,0,1.]])
    point=corrected(q,read(DIR/'pose.json')['coef'])
    return frame,frame@(scene['top']-point-[0,0,5])
def net():
    nn=torch.nn
    return nn.Sequential(nn.Linear(9,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,7))
def vec(d):
    x=d/d.new_tensor([15,4,25])
    return torch.cat([x,x.abs(),x.square().clamp_max(9)],1)
def train():
    if not (DIR/'near_data.json').exists():prepare()
    rows=read(DIR/'edges.json')
    t,v,s=[np.array([r['split']==k for r in rows]) for k in ('train','val','test')]
    print([int(i.sum()) for i in [t,v,s]],flush=True)
    cache=np.load(OUT/'features.npz')
    features=dict(zip(cache['paths'],cache['x']))
    x=np.stack([features[r['image']] for r in rows]).astype(float)
    basis,base=map(np.stack,zip(*(feature(r['state'],r['scene']) for r in rows)))
    def local(k):return np.einsum('bij,bj->bi',basis,[r[k] for r in rows])
    truth=local('remaining')
    err=truth-base
    def ridge(mask,l):
        mean=x[mask].mean(0)
        z=x-mean
        bias=np.median(err[mask],0)
        kernel=z[mask]@z[mask].T
        coef=z[mask].T@np.linalg.solve(kernel+l*np.eye(mask.sum())*np.trace(kernel)/mask.sum(),err[mask]-bias)
        return base+z@coef+bias,dict(mean=mean,bias=bias,coef=coef)
    trials=[]
    for l in [.01,.1,1,10,100]:
        d,_=ridge(t,l)
        trials.append((score(d[v]-truth[v])['mean'],l))
    _,l=min(trials)
    d,w=ridge(t,l)
    np.savez(OUT/'vision.npz',**w)
    print('before',score(err[s]),'after',score(d[s]-truth[s]),trials,flush=True)
    groups=np.array([int(r['episode'][-10:-5],16)%5 for r in rows])
    for k in range(5):
        m=t&(groups==k)
        d[m]=ridge(t&~m,l)[0][m]
    edge=np.array([r['edge'] for r in rows])
    bias=np.median(truth[t]-edge[t],axis=0)
    alpha=np.array([.65,1.,.8])
    d+=alpha*(edge+bias-d)
    np.savez(OUT/'guard.npz',bias=bias,alpha=alpha)
    torch.manual_seed(21)
    def f(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
    target=f(local('label'))
    phase=torch.tensor([r['phase'] for r in rows],device='cuda')
    idx=torch.tensor(np.where(t)[0],device='cuda')
    hist=[];best=1e6
    for mix in (96,256,512,1024):
        model=net().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        for step in range(1,1001):
            i=idx[torch.randint(len(idx),(48,),device='cuda')]
            sign=torch.sign(torch.randn(48,3,device='cuda'));sign[:,2]=1
            aug=torch.rand(mix,3,device='cuda')*f([54,18,50])-f([27,9,42])
            a,b,c=aug.T
            close=(a.abs()<=15)&(b.abs()<=5)&(c>=-2.5)&(c<=7)
            align=(a.abs()>15)|(b.abs()>4)|((c<=-15)&((a.abs()>13.5)|(b.abs()>2.5)))
            mode=torch.where(close,2,torch.where(align,torch.where((c<=-15)|((c<=-8)&(b.abs()<=5.5)&(a.abs()<=15)),0,3),torch.where(c<0,1,3)))
            move=aug.clone();move[:,2]=0
            move*=6/move.norm(dim=1,keepdim=True).clamp_min(6)
            move[mode!=0]=0;move[mode==1,2]=(c[mode==1]/2).clamp_min(-10)
            inputs=torch.cat([f(d)[i]*sign,aug.clone()])
            inputs[:,:2].abs_()
            pred=model(vec(inputs))
            labels=torch.cat([target[i]*sign,move])
            labels[:,:2].abs_()
            loss=torch.nn.functional.cross_entropy(pred[:,3:],torch.cat([phase[i],mode]))+torch.nn.functional.smooth_l1_loss(pred[:,:3]*6,labels)
            opt.zero_grad();loss.backward();opt.step()
            if step%50:continue
            inputs=f(d)
            inputs[:,:2].abs_()
            raw=model(vec(inputs)).detach().cpu().numpy()
            cls=raw[:,3:].argmax(1)
            delta=raw[:,:3]*6
            delta[:,:2]*=np.sign(d[:,:2])
            def metrics(mask):
                true=phase.cpu().numpy()
                return dict(n=int(mask.sum()),hits=int(sum(cls[mask]==true[mask])),premature=int(sum(mask&(cls==2)&(true!=2))),
                        error=score((delta-local('label'))[mask])['mean'],by_class=[int(sum(mask&(true==k)&(cls==k))) for k in range(4)])
            val=metrics(v)
            cost=val['error']-.08*val['hits']+.15*val['premature']-.8*sum(n/m for n,m in zip(val['by_class'],[8,30,11,2]))
            hist.append(dict(step=step,mix=mix,val=val))
            if cost<best:
                best=cost
                torch.save(model.state_dict(),OUT/'guard.pt')
                selected=dict(**hist[-1],test=metrics(s),rows=[dict(image=r['image'],phase=int(cls[j]),truth=r['phase'],delta=(basis[j].T@delta[j]).tolist(),remaining=(basis[j].T@d[j]).tolist()) for j,r in enumerate(rows) if s[j]])
    print(selected['test'],selected['mix'],selected['step'])
    save('guard.json',dict(**selected,history=hist,dist=score(d[s]-truth[s]),raw=score(err[s]),search=trials))
if __name__=='__main__':train()
