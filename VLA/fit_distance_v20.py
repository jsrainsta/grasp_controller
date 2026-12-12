"""Train visual residual and an action network. Use out-of-fold distances on training examples."""
from fit_v20 import *
from near_v14 import extra
from v20_policy import NearRefiner,near_features

def fit():
    data=[r for r in v1.read(BACK/'geometry.json') if r['task']==2]
    cache=np.load(T/NEAR_DIR/'features.npz')
    assert list(cache['digests'])==[r['ids'][0] for r in data]
    images=cache['images'].astype(float)
    side=np.stack([extra(r['state'],r['target']) for r in data])
    x=np.c_[images,side]
    prior=np.array([r['prior'] for r in data])
    y=np.array([r['remaining'] for r in data])-prior
    train,val,test=[np.array([r['split']==s for r in data]) for s in ['train','val','test']]
    def solve(mask):
        mean=x[mask].mean(0);bias=y[mask].mean(0)
        z=x-mean
        blocks=[z[:,:images.shape[1]],z[:,images.shape[1]:]]
        factors=[a/(b[mask]**2).sum()*mask.sum() for a,b in zip((1,.1),blocks)]
        kernel=sum(a*b[mask]@b[mask].T for a,b in zip(factors,blocks))
        w=np.linalg.solve(kernel+10*np.eye(mask.sum()),y[mask]-bias)
        coef=np.vstack([b[mask].T@w*a for b,a in zip(blocks,factors)])
        return prior+z@coef+bias,dict(mean=mean,bias=bias,coef=coef)
    d,weights=solve(train)
    np.savez(OUT/'distance.npz',**weights)
    folds=np.array([int(r['episode'][-10:-5],16)%5 for r in data])
    for i in range(5):
        mask=train&(folds==i)
        d[mask]=solve(train&~mask)[0][mask]
    np.save(OUT/'distance_oof.npy',d)
    torch.manual_seed(20)
    old=torch.load(OUT/'action_cache.pt',weights_only=True)
    v=near_features(old,d)
    phase=torch.tensor([r['phase'] for r in data],device='cuda')
    action=torch.tensor([r['label'] for r in data],device='cuda')/torch.tensor([6,6,8],device='cuda')
    rem=torch.tensor([r['remaining'] for r in data],device='cuda')/torch.tensor([15,8,35],device='cuda')
    head=NearRefiner().cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.02)
    best=1e9;history=[]
    idx=torch.tensor(np.where(train)[0],device='cuda')
    for step in range(1,1201):
        head.train()
        i=idx[torch.randint(len(idx),(64,),device='cuda')]
        out=head(v[i])
        loss=F.cross_entropy(out[:,3:7],phase[i],weight=torch.tensor([2.,1.,1.,2.],device='cuda'))
        loss+=4*F.smooth_l1_loss(out[:,:3],action[i])+F.smooth_l1_loss(out[:,7:10],rem[i])
        opt.zero_grad();loss.backward();opt.step()
        if step%25:continue
        head.eval()
        pred=head(v).detach().cpu().numpy()
        s,rows=stats(data,pred,'val')
        s=s['near']
        recall=np.mean([np.mean([r['hit'] for r in rows if r['phase']==k]) for k in range(4)])
        cost=s['error']+.08*s['premature']-4*recall
        history.append(dict(step=step,validation=s,recall=recall))
        if cost<best:
            best=cost
            save_file(head.state_dict(),OUT/'final.safetensors')
            scores,rows=stats(data,pred,'test')
            selected=dict(step=step,test=scores['near'],rows=rows)
    print(selected['step'],selected['test'])
    v1.write(BACK/'final.json',dict(**selected,history=history))
if __name__=='__main__':fit()
