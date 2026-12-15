from fit_v20 import *
from v20_policy import V20
from spatial22 import Head,NAME,pixels

def main():
    data=v1.read(OUT/'samples.json')
    meta=v1.read(T/'V1.1_first_frame_20261210_run2/evaluation.json')
    enc=v1.Encoder(Path(meta['base']),Path(meta['backbone']))
    m=V20(enc,OUT,refine=False).m
    native,side=pack(m,data)
    ix=[i for i,r in enumerate(data) if r['task']==2]
    rows=[data[i] for i in ix]
    folder=T/NAME
    folder.mkdir(exist_ok=False)
    report=BACK.parent/NAME
    report.mkdir(exist_ok=False)
    v1.write(report/'samples.json',rows)
    v1.write(folder/'samples.json',rows)
    idx=torch.tensor(ix,device='cuda')
    z=side[idx].detach()
    def values(k):return torch.tensor([r[k] for r in rows],device='cuda',dtype=torch.float)
    q=values('state')
    images=torch.stack([pixels(r['image']) for r in rows]).cuda()
    y=values('label')/q.new_tensor([6,6,8])
    rem=values('remaining')/q.new_tensor([15,8,35])
    phase=values('phase').long()
    train=torch.tensor([i for i,r in enumerate(rows) if r['split']=='train'],device='cuda')
    params={k:p.requires_grad_(True) for k,p in m.named_parameters() if trainable(k)}
    initial={k:p.detach().clone() for k,p in params.items()}
    print('parameters',sum(p.numel() for p in params.values()),flush=True)
    best=float('inf')
    history=[]
    for seed,power,aux in [(25,.6,2.),(26,1.,3.),(27,.8,5.)]:
        torch.manual_seed(seed)
        m.load_state_dict(initial,strict=False)
        head=Head().cuda()
        head.fit(z[train],q[train])
        opt=torch.optim.AdamW([dict(params=list(params.values()),lr=5e-5),dict(params=head.parameters(),lr=.001)])
        weights=torch.bincount(phase[train]).float()[phase[train]]**(-power)
        def loss(out,i):
            return F.cross_entropy(out[:,3:7],phase[i])+2*F.smooth_l1_loss(out[:,:3],y[i])+aux*F.smooth_l1_loss(out[:,7:10],rem[i])
        for step in range(1,351):
            head.train()
            i=train[torch.multinomial(weights,48,replacement=True)]
            a=native(idx[i])
            im=images[i]
            im=(im*(.75+.5*torch.rand(48,1,1,1,device='cuda'))+.05*torch.randn_like(im)).clamp(0,1)
            out=head(a,z[i],q[i],im)
            total=loss(out,i)+.2*loss(a,i)
            flip=head(torch.zeros_like(a),z[i],q[i],im.flip(3))
            sign=q.new_tensor([1,-1,1])
            total+=.5*(F.cross_entropy(flip[:,3:7],phase[i])+2*F.smooth_l1_loss(flip[:,:3],y[i]*sign)+aux*F.smooth_l1_loss(flip[:,7:10],rem[i]*sign))
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(params.values(),1.)
            opt.step()
            if step%25:continue
            head.eval()
            with torch.no_grad():
                raw=torch.cat([native(b) for b in idx.split(32)])
                pred=head(raw,z,q,images).cpu().numpy()
            val,details=stats(rows,pred,'val')
            s=val['near']
            recall=np.mean([np.mean([r['hit'] for r in details if r['phase']==k]) for k in range(4)])
            cost=s['error']+3*(1-recall)+.15*s['premature']
            history.append(dict(seed=seed,step=step,cost=float(cost),val=s))
            if cost<best:
                best=cost
                save_file({k:p.detach().contiguous() for k,p in params.items()},folder/'expert.safetensors')
                save_file(head.state_dict(),folder/'head.safetensors')
                selected=history[-1]
                print(selected,flush=True)
    v1.write(report/'training.json',dict(selected=selected,history=history))
if __name__=='__main__':main()
