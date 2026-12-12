"""Fit last native SmolVLA expert block with cached, frozen multimodal prefix."""
from train_v20 import *
from v20_policy import decode,context,Adapter
from torch.nn import functional as F
from safetensors.torch import load_file
import copy


def pack(m,data):
    # Cache the frozen first 15 action blocks. Only the final cross-attention uses this input.
    tail=m.vlm_with_expert.lm_expert.layers[15]
    hidden=[]
    def collect(_,args): hidden.append(args[0].detach().clone())
    handle=tail.input_layernorm.register_forward_pre_hook(collect)
    pads=[];last=[];side=[]
    with torch.no_grad():
        for i in range(0,len(data),8):
            pad,states=torch.load(OUT/f'cache{i}.pt',weights_only=True)
            pads.append(pad);last.append(states[-1])
            kv={j:dict(key_states=k.float().cuda(),value_states=v.float().cuda()) for j,(k,v) in enumerate(states)}
            ref=expert(m,pad.cuda(),kv)
            side.append(context(kv,pad.cuda()))
    handle.remove()
    h=torch.cat(hidden)
    mask=torch.cat(pads).cuda()
    key,val=torch.cat(last,dim=1).float().cuda()
    def run(idx):
        inp=h[idx]
        att,_=m.vlm_with_expert.forward_cross_attn_layer(
            m.vlm_with_expert.get_model_layers([m.vlm_with_expert.get_vlm_model().text_model,m.vlm_with_expert.lm_expert]),
            [None,inp],15,mask[idx].sum(1,keepdim=True),mask[idx,None,:],len(idx),64,
            use_cache=True,fill_kv_cache=False,past_key_values={15:dict(key_states=key[idx],value_states=val[idx])})
        z=inp+tail.self_attn.o_proj(att[0].to(tail.self_attn.o_proj.weight.dtype))
        z=z+tail.mlp(tail.post_attention_layernorm(z))
        return -m.action_out_proj(m.vlm_with_expert.lm_expert.norm(z).float())[:,0,:11]
    idx=torch.arange(i,len(data),device='cuda')
    torch.testing.assert_close(run(idx),ref,atol=.0001,rtol=.0001)
    return run,torch.cat(side)


def stats(data,output,split):
    rows=[]
    for r,out in zip(data,output):
        if r['split']!=split:continue
        a=decode(out,r['task'])
        row=dict(**r,prediction=a)
        if r['task']==0:
            x,y=a['center'];l,t,u,b=r['box']
            row.update(hit=bool(l<=x<=u and t<=y<=b),err=float(np.linalg.norm([x-r['label'][0],y-r['label'][1]])))
        if r['task'] in (1,2,3):
            row['err']=float(np.linalg.norm(np.subtract(a.get('xyz',a.get('delta_mm')),r['label'])))
        if r['task']==2:
            row.update(hit=bool(r['phase']==out[3:7].argmax()),premature=bool(r['phase']!=2 and out[3:7].argmax()==2))
        if r['task']==4:row['hit']=bool(r['held']==a['held'])
        rows.append(row)
    scores={}
    for j,task in enumerate(TASKS):
        items=[r for r in rows if r['task']==j]
        if not items:continue
        scores[task]=dict(n=len(items),hits=sum(r.get('hit',False) for r in items),
                         error=np.mean([r.get('err',0.) for r in items]).item(),
                         premature=sum(r.get('premature',False) for r in items))
    return scores,rows


def fit():
    torch.manual_seed(20)
    data=v1.read(OUT/'samples.json')
    meta=v1.read(T/'V1.1_first_frame_20261210_run2/evaluation.json')
    enc=v1.Encoder(Path(meta['base']),Path(meta['backbone']))
    m=enc.model.model
    m.vlm_with_expert.lm_expert.layers[15].float()
    m.vlm_with_expert.lm_expert.norm.float()
    native,side=pack(m,data)
    adapter=Adapter().cuda()
    params={k:p.requires_grad_(True) for k,p in m.named_parameters() if trainable(k)}
    print('trained parameters',sum(p.numel() for p in params.values()),flush=True)
    opt=torch.optim.AdamW([dict(params=list(params.values()),lr=.000025),
                           dict(params=adapter.parameters(),lr=.001)],weight_decay=.02)
    def tensor(values,dtype=torch.float):return torch.tensor(np.array(values),dtype=dtype,device='cuda')
    tasks=tensor([r['task'] for r in data],torch.long)
    y=(tensor([r['label'] for r in data])-tensor(CENTER)[tasks])/tensor(SCALE)[tasks]
    phase=tensor([r.get('phase',0) for r in data],torch.long)
    hold=tensor([r.get('held',0) for r in data])
    remain=tensor([r.get('remaining',[0]*3) for r in data])/tensor([15,8,35])
    train=[i for i,r in enumerate(data) if r['split']=='train']
    adapter.mean.copy_(side[train].mean(0))
    adapter.std.copy_(side[train].std(0).clamp_min(.00001))
    def run(idx):return adapter(native(idx),side[idx],tasks[idx])
    weights=tensor([([1.6,1,2.8,3.2][r['phase']] if r['task']==2 else
                    2 if r.get('multi') else 1) if i in train else 0 for i,r in enumerate(data)])
    history=[];best=1e9
    for step in range(1,801):
        adapter.train()
        idx=torch.multinomial(weights,48,replacement=True)
        out=run(idx)
        t=tasks[idx]
        loss=F.smooth_l1_loss(out[:,:3],y[idx],reduction='none').sum(1)*(t!=4)
        loss+=((F.cross_entropy(out[:,3:7],phase[idx],reduction='none')+
                F.smooth_l1_loss(out[:,7:10],remain[idx],reduction='none').sum(1))*(t==2))
        loss+=F.binary_cross_entropy_with_logits(out[:,10],hold[idx],reduction='none')*(t==4)
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(params.values(),1.)
        opt.step()
        if step%50:continue
        adapter.eval()
        with torch.no_grad():
            pred=torch.cat([run(i) for i in torch.arange(len(data),device='cuda').split(32)]).cpu().numpy()
        s,_=stats(data,pred,'val')
        cost=s['select']['error']/100+s['hover']['error']/20+s['near']['error']/3+1-s['near']['hits']/s['near']['n']+.05*s['near']['premature']+s['lift']['error']/5
        history.append(dict(step=step,cost=cost,validation=s))
        print(step,round(cost,3),[round(v['error'],2) for v in s.values()],s['near']['hits'],flush=True)
        if cost<best:
            best=cost
            save_file({k:p.detach().cpu().contiguous() for k,p in params.items()},OUT/'expert2.safetensors')
            save_file({k:p.detach().cpu().contiguous() for k,p in adapter.state_dict().items()},OUT/'adapter.safetensors')
            test,rows=stats(data,pred,'test')
            selected=dict(step=step,validation=s,test=test,rows=rows)
    v1.write(BACK/'evaluation.json',dict(**selected,history=history))
    print(selected['step'],selected['test'],flush=True)


if __name__=='__main__':fit()
