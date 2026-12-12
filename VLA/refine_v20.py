"""Third experiment: compare a common policy with and without observable first-frame geometry."""
from fit_v20 import *
from near_v14 import prior

def geometry():
    data=v1.read(BACK/'samples.json')
    for r in data:
        if r['task']==2:
            src=v1.local(v1.read(v1.REPORTS/r['episode'])['source'])
            obs=v1.read(src)['scene_registration']['nominal_scene_geometry']
            r['top']=obs['box_top_center_base_cm']
            r['up']=(-np.array(obs['support_down_normal_base'])).tolist()
            r['prior']=prior(r['state'],np.array(r['top'])*10,r['up']).tolist()
    v1.write(BACK/'geometry.json',data)
    return data

def fit():
    data=geometry()
    torch.manual_seed(20)
    meta=v1.read(T/'V1.1_first_frame_20261210_run2/evaluation.json')
    enc=v1.Encoder(Path(meta['base']),Path(meta['backbone']))
    from v20_policy import V20,NearRefiner,near_features
    policy=V20(enc,OUT,refine=False)
    raw,side=pack(policy.m,data)
    items=[r for r in data if r['task']==2]
    with torch.no_grad():
        idx=torch.tensor([i for i,r in enumerate(data) if r['task']==2],device='cuda')
        old=torch.cat([policy.adapter(raw(i),side[i],[2]*len(i)) for i in idx.split(32)])
    torch.save(old,OUT/'action_cache.pt')
    v=near_features(old,[r['prior'] for r in items])
    train=torch.tensor([i for i,r in enumerate(items) if r['split']=='train'],device='cuda')
    phase=torch.tensor([r['phase'] for r in items],device='cuda')
    y=torch.tensor([r['label'] for r in items],device='cuda')/torch.tensor([6,6,8],device='cuda')
    rem=torch.tensor([r['remaining'] for r in items],device='cuda')/torch.tensor([15,8,35],device='cuda')
    head=NearRefiner().cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.02)
    best=1e9;history=[]
    for step in range(1,801):
        head.train()
        i=train[torch.randint(len(train),(48,),device='cuda')]
        out=head(v[i])
        loss=F.cross_entropy(out[:,3:7],phase[i],weight=torch.tensor([1.6,1.,1.,2.],device='cuda'))
        loss+=3*F.smooth_l1_loss(out[:,:3],y[i])+F.smooth_l1_loss(out[:,7:10],rem[i])
        opt.zero_grad();loss.backward();opt.step()
        if step%25:continue
        head.eval()
        pred=head(v).detach().cpu().numpy()
        s,_=stats(items,pred,'val')
        s=s['near']
        cost=s['error']+.15*s['premature']-.05*s['hits']
        history.append(dict(step=step,validation=s))
        if cost<best:
            best=cost
            save_file(head.state_dict(),OUT/'refine.safetensors')
            scores,rows=stats(items,pred,'test')
            selected=dict(step=step,test=scores['near'],rows=rows)
    print(selected['step'],selected['test'])
    v1.write(BACK/'refined.json',dict(**selected,history=history))
if __name__=='__main__':fit()
