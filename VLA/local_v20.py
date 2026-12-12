"""Train mirrored actions in the box frame using only training data and synthetic relative poses."""
from fit_v20 import *
from v20_policy import NearRefiner,local_features,axes

def fit():
    torch.manual_seed(20)
    data=[r for r in v1.read(BACK/'geometry.json') if r['task']==2]
    def tensor(x):return torch.tensor(np.array(x),device='cuda',dtype=torch.float32)
    frames=[]
    for r in data:
        scene=v1.read(v1.local(v1.read(v1.REPORTS/r['episode'])['source']))
        frames.append(axes(r['up'],scene['geometry']['selected']['length_axis_base']))
    frames=tensor(frames)
    old=torch.load(OUT/'action_cache.pt',weights_only=True)
    dist=tensor(np.load(OUT/'distance_oof.npy'))
    def local(d):return torch.einsum('bij,bj->bi',frames,d)
    d=local(dist)
    phase=torch.tensor([r['phase'] for r in data],device='cuda')
    action=local(tensor([r['label'] for r in data]))
    rem=local(tensor([r['remaining'] for r in data]))
    head=NearRefiner().cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.02)
    idx=torch.tensor([i for i,r in enumerate(data) if r['split']=='train'],device='cuda')
    best=1e9;history=[]
    scale=tensor([6,6,8]);rs=tensor([15,8,35])
    for step in range(1,1201):
        head.train()
        i=idx[torch.randint(len(idx),(48,),device='cuda')]
        signs=torch.sign(torch.randn(48,3,device='cuda'));signs[:,2]=1
        synth=torch.rand(48,3,device='cuda')*tensor([56,20,46])-tensor([28,10,40])
        x,y,z=synth.T
        align=(x.abs()>13.5)|(y.abs()>3)
        kind=torch.where(align,torch.where(z<-15,0,3),torch.where(z<-2.5,1,torch.where(z<6,2,3)))
        move=synth.clone();move[:,2]=0
        move*=6/move.norm(dim=1,keepdim=True).clamp_min(6)
        move[kind!=0]=0
        move[kind==1,2]=(z[kind==1]*.5).clamp_min(-10)
        v=local_features(torch.cat([old[i],torch.zeros_like(old[i])]),torch.cat([d[i]*signs,synth]))
        out=head(v)
        loss=F.cross_entropy(out[:,3:7],torch.cat([phase[i],kind]))
        loss+=5*F.smooth_l1_loss(out[:,:3],torch.cat([action[i]*signs,move])/scale)
        loss+=2*F.smooth_l1_loss(out[:,7:10],torch.cat([rem[i]*signs,synth])/rs)
        opt.zero_grad();loss.backward();opt.step()
        if step%50:continue
        head.eval()
        pred=head(local_features(old,d)).detach()
        for sl,s in [(slice(0,3),scale),(slice(7,10),rs)]:
            pred[:,sl]=torch.einsum('bij,bi->bj',frames,pred[:,sl]*s)/s
        pred=pred.cpu().numpy()
        s,rows=stats(data,pred,'val')
        s=s['near']
        recall=np.mean([np.mean([r['hit'] for r in rows if r['phase']==k]) for k in range(4)])
        cost=s['error']+.08*s['premature']-4*recall
        history.append(dict(step=step,validation=s,recall=recall))
        if cost<best:
            best=cost
            save_file(head.state_dict(),OUT/'local.safetensors')
            scores,rows=stats(data,pred,'test')
            selected=dict(step=step,test=scores['near'],rows=rows)
    print(selected['step'],selected['test'])
    v1.write(BACK/'local.json',dict(**selected,history=history))
if __name__=='__main__':fit()
