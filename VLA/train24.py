from observe24 import *
from pathlib import Path
import json,statistics
from safetensors.torch import load_file,save_file
from train_first_frame_v12 import Dense
T=Path('E:/medicine_vla/training')
D=T/'V2.4_20261215'
B=Path(__file__).with_name(D.name)
data=json.loads((B/'samples.json').read_text(encoding='utf8'))
# Include a recorded lower adjustment with complete pitch metadata in training.
for r in data:
    if r.get('pair')==0:r['split']='train'
    if r.get('pair')==23:r['split']='test'
assert not {r['path'] for r in data if r['split']=='train'} & {r['path'] for r in data if r['split']!='train'}
grid=torch.load(D/'observe.pt',map_location='cpu',weights_only=True)
import sys
focus='--focus' in sys.argv
partial='--partial' in sys.argv
extra='--extra' in sys.argv or focus or partial
if extra:
    mix=json.loads((B/'extra.json').read_text(encoding='utf8'))
    held={r['path'] for r in data if r['split']!='train'}
    bad={r['grid'] for r in mix if r['path'] in held}
    mix=[r for r in mix if r['grid'] not in bad]
    grid=torch.cat([grid,torch.load(D/'extra.pt',map_location='cpu',weights_only=True)[[r['grid'] for r in mix]]])
    data.extend(mix)
if partial:
    data.extend(json.loads((B/'partial.json').read_text(encoding='utf8')))
    grid=torch.cat([grid,torch.load(D/'partial.pt',map_location='cpu',weights_only=True)])
weight=D/('partial.safetensors' if partial else 'focus.safetensors' if focus else 'active.safetensors' if extra else 'observe.safetensors')
width=grid.shape[1]
box=Dense(width).cuda().eval()
box.load_state_dict(load_file(T/'V2.31_20261215/mix.safetensors'))
torch.set_num_threads(2)
def tensor(x):return torch.tensor(x,device='cuda')
target=tensor([r['target'] for r in data])
y=tensor([r['label'] for r in data])
with torch.no_grad():
    X=torch.cat([features(g,box(g),target[i:i+64],focus) for i in range(0,len(grid),64) for g in [grid[i:i+64].cuda()]])
def ids(split,kind=None):
    return tensor([i for i,r in enumerate(data) if r['split']==split and (not kind or r['kind']==kind)]).long()
def stats(pred,idx):
    return torch.bincount(4*y[idx]+pred[idx],minlength=16).reshape(4,4).cpu().tolist()
best=-1
hist=[]
for seed,boost in [(240,4),(241,10),(242,2)]:
    torch.manual_seed(seed)
    model=Decision(width).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00065)
    train=torch.cat([ids('train')]+[ids('train',kind) for kind in ('before','after','other','partial') for _ in range(boost)])
    for epoch in range(1,31):
        model.train()
        for ix in train[torch.randperm(len(train),device='cuda')].split(48):
            loss=nn.functional.cross_entropy(model(X[ix]),y[ix],weight=tensor([1.,1.25,1.25,1.6]))
            opt.zero_grad();loss.backward();opt.step()
        if epoch%2:continue
        model.eval()
        with torch.no_grad():
            pred=torch.cat([model(x) for x in X.split(96)]).argmax(1)
            m=tensor(stats(pred,ids('val')))
            rate=m.diag()/m.sum(1)
            def acc(k):
                j=ids('val',k)
                return (pred[j]==y[j]).float().mean().item()
            score=rate.mean().item()+.25*acc('before')+.15*acc('after')+.12*acc('other')+.15*acc('original')
            row=dict(seed=seed,epoch=epoch,boost=boost,val=m.tolist(),score=score)
            hist.append(row)
            if score>best:
                chosen=row;best=score
                save_file(model.state_dict(),weight)
                print(row)
model.load_state_dict(load_file(weight))
with torch.no_grad():
    prob=torch.cat([model(x) for x in X.split(96)]).softmax(1)
    pred=prob.argmax(1)
test={k or 'all':stats(pred,ids('test',k)) for k in [None,'before','after','original','crop','other','tight']}
print(test)
for r,p in zip(data,prob.tolist()):r['prob']=p
motions={}
for label in (1,2):
    group=[r['motion'] for r in data if r['kind']=='before' and r['split']=='train' and r['label']==label and r['motion'][0] is not None]
    motions[ACTIONS[label]]=[round(max(0,statistics.median(v)) if i==1 else statistics.median(v),2) for i,v in enumerate(zip(*group))]
print(motions)
(D/('partial_motion.json' if partial else 'focus_motion.json' if focus else 'active_motion.json' if extra else 'motion.json')).write_text(json.dumps(motions))
(B/('partial_report.json' if partial else 'focus.json' if focus else 'active.json' if extra else 'report.json')).write_text(json.dumps(dict(chosen=chosen,history=hist,test=test,rows=data,motions=motions),ensure_ascii=False,indent=1),encoding='utf8')
