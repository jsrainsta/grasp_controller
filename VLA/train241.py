from observe24 import *
from pathlib import Path
import json,shutil
from safetensors.torch import load_file,save_file
from train_first_frame_v12 import Dense
T=Path('E:/medicine_vla/training')
D=T/'V2.4_20261215'
O=T/'V2.41_20261216'
B=Path(__file__).with_name(O.name)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
data=read(B.with_name(D.name)/'active.json')['rows']
mix=[r['grid'] for r in data if r['kind']=='mixed']
new=read(B/'data.json')
held={r['path'] for r in data if r['split']!='train'}
idx=[i for i,r in enumerate(new) if r['path'] not in held]
grid=torch.cat([load(D/'observe.pt'),load(D/'extra.pt')[mix],load(O/'new.pt')[idx]])
old_count=len(data)
data.extend(new[i] for i in idx)
assert len(data)==len(grid)
assert not {r['path'] for r in data if r['split']=='train'} & {r['path'] for r in data if r['split']!='train'}
width=grid.shape[1]
torch.set_num_threads(2)
box=Dense(width).cuda().eval()
box.load_state_dict(load_file(T/'V2.31_20261215/mix.safetensors'))
def ten(x):return torch.tensor(x,device='cuda')
y=ten([r['label'] for r in data])
target=ten([r['target'] for r in data])
with torch.no_grad():
    X=torch.cat([features(g,box(g),target[i:i+64]) for i in range(0,len(grid),64) for g in [grid[i:i+64].cuda()]])
def ids(split,kind=None):
    return ten([i for i,r in enumerate(data) if r['split']==split and (not kind or r['kind']==kind)]).long()
model=Decision(width).cuda()
base=load_file(D/'active.safetensors')
model.load_state_dict(base)
@torch.no_grad()
def evaluate():
    model.eval()
    return combine(torch.cat([model(g) for g in X.split(96)]),fixed).softmax(1)
with torch.no_grad():
    model.eval()
    fixed=torch.cat([model(g) for g in X.split(96)])
def combine(logits,ref):
    return ref+torch.nn.functional.pad((logits-ref)[:,2:3],(2,1)) if trial=='d' else logits
trial='a'
prior=evaluate()
def stats(p,ix):
    return torch.bincount(4*y[ix]+p[ix].argmax(1),minlength=16).reshape(4,4).cpu().tolist()
best=-1;hist=[]
val=ids('val');tv=ids('val','today')
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--trial',choices=list('abcd'),default='d')
trial=parser.parse_args().trial
file=O/('candidate_'+trial+'.safetensors')
plans={'a':[(41,.00006,2),(42,.00015,5),(43,.00003,8)],'b':[(44,.00006,4),(45,.00015,5),(46,.00003,8)],'c':[(47,.00006,4),(48,.00015,5),(49,.00003,8)],'d':[(50,.00006,4),(51,.00015,5),(52,.00003,8)]}
for seed,lr,repeat in plans[trial]:
    torch.manual_seed(seed)
    model.load_state_dict(base)
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    train=torch.cat([ids('train')]+[ids('train','today')]*repeat+[ids('train','before')]*4)
    for epoch in range(1,17):
        model.train()
        for ix in train[torch.randperm(len(train),device='cuda')].split(64):
            logits=combine(model(X[ix]),fixed[ix])
            loss=nn.functional.cross_entropy(logits,y[ix],reduction='none')
            dist=-(prior[ix]*logits.log_softmax(1)).sum(1)
            preserve=(ix<old_count) & (y[ix]!=2)
            if trial=='a':loss=(loss+dist*(ix<old_count).float()*1.5).mean()
            elif trial=='b':loss=torch.where(ix<old_count,loss*.25+dist*5,loss).mean()
            elif trial=='c':loss=torch.where(preserve,dist*5+loss*.1,loss).mean()
            else:loss=torch.where(ix<old_count,loss*.5+dist*2,loss).mean()
            opt.zero_grad();loss.backward();opt.step()
        p=evaluate()
        mat=ten(stats(p,val))
        score=float((mat.diag()/mat.sum(1)).mean()+.18*p[tv,y[tv]].mean()+.12*p[ids('val','before'),y[ids('val','before')]].mean()-.5*mat[0,2]/mat[0].sum()-(0 if trial=='a' else .2)*(p[val]-prior[val]).abs().sum(1).mean())
        row=dict(seed=seed,epoch=epoch,lr=lr,repeat=repeat,score=score,val=mat.tolist())
        hist.append(row)
        if score>best:
            chosen=row;best=score
            save_file(model.state_dict(),file)
model.load_state_dict(load_file(file))
curr=evaluate()
print(chosen)
out=dict(chosen=chosen,history=hist,training=len(ids('train')),today=[])
for name,p in [('old',prior),('new',curr)]:
    out[name]={k or 'all':stats(p,ids('test',k)) for k in [None,'before','after','original','tight','other','crop','today']}
    print(name,out[name])
for i,r in enumerate(data):
    if r['kind']=='today':
        out['today'].append(dict(r,old_scores=prior[i].tolist(),new_scores=curr[i].tolist()))
        print(r['frame'],r['split'],r['label'],int(prior[i].argmax()),int(curr[i].argmax()),round(float(curr[i,2]),3))
shutil.copyfile(D/'active_motion.json',O/'active_motion.json')
(B/('candidate_'+trial+'.json')).write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding='utf8')
