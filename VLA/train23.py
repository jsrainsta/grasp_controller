from cache23 import *
from train_first_frame_v12 import Dense,annotations,decode,score_sets,summary
from safetensors.torch import load_file
from torch import nn
from boardless21 import tcp
from policy23 import closure,inputs
torch.manual_seed(2315)
torch.set_num_threads(2)
# Hand marked outer extents, paired shots share one split.
marks=[
([15,16,21,23,26,32,40],{0:[263,89,400,435]}),
([42,49,55],{0:[244,104,383,451]}),
([64,65],{0:[53,110,232,464]}),([66],{0:[96,120,281,478]}),
([67,68],{1:[250,87,390,422]}),
([74,75],{0:[122,86,282,420],1:[375,80,517,420]}),
([77,82],{0:[90,83,272,430],1:[388,80,536,437]}),
(list(range(88,94)),{2:[279,73,413,455]}),
([94],{1:[101,99,280,459],2:[382,81,531,473]}),
([99],{1:[81,102,252,472],2:[348,87,489,480]}),
([107,108],{0:[100,110,272,468],2:[337,76,473,466]}),
([109],{0:[48,105,240,468],2:[337,76,473,466]})]
old=v1.read(T/BOX_DIR/'dataset_manifest.json')
rows=old+[dict(path=str(files[i]),labels=l,count=len(l),source='manual',split='test' if g in [2,3,5,10,11] else 'train',group=g,idx=len(old)+i) for g,(ids,l) in enumerate(marks) for i in ids]
for i,r in enumerate(old):r['idx']=i
v1.write(B/'frames.json',rows)
grid=torch.load(D/'grid.pt',weights_only=True,map_location='cuda')
model=Dense(grid.shape[1]).cuda()
model.load_state_dict(load_file(T/BOX_DIR/'box_head.safetensors'))
def predict():
    with torch.no_grad():return (*decode(model(grid[[r['idx'] for r in rows]]),relative=True),.25)
prior=predict()
opt=torch.optim.AdamW(model.parameters(),lr=.00038)
def train(data,epochs):
    aug=[]
    for r in data:
        for dx in ([0] if r['source']!='manual' else range(-3,4)):
            for dy in ([0] if r['source']!='manual' else [-1,0,1]):
                labels={k:np.array(b)+[80*dx,60*dy]*2 for k,b in r['labels'].items()}
                if any(min(b[:2])< -18 or b[2]>658 or b[3]>505 for b in labels.values()):continue
                aug.append((grid[r['idx']].roll((dy,dx),(1,2)),dict(labels=labels)))
    X=torch.stack([x for x,r in aug])
    heat,l=annotations([r for x,r in aug])
    y=torch.zeros(len(X),3,4,8,8,device='cuda')
    for i,c,v,u,b in l:y[i,c,:,v,u]=torch.tensor(b-[(u+.5)/8,(v+.5)/8]*2,device='cuda')
    for epoch in range(epochs):
        for ix in torch.randperm(len(X),device='cuda').split(32):
            h=heat[ix]
            out=model(X[ix])
            loss=nn.functional.binary_cross_entropy_with_logits(out[:,:,0],h,weight=1+19*h)+15*((out[:,:,1:]-y[ix]).square()*h[:,:,None]).sum()/h.sum()/8
            opt.zero_grad();loss.backward();opt.step()
    print('trained',len(aug),epochs)
def evaluate(name):
    new=predict()
    details=score_sets(rows,new,prior,{})
    stats={}
    for split in ('board','held','all'):
        ids=[i for i,r in enumerate(rows) if (r in old and r['split']=='test' if split=='board' else r['source']=='manual' and (split=='all' or r['split']=='test'))]
        paths={rows[i]['path'] for i in ids}
        sub=[r for r in details if r['path'] in paths]
        stats[split]=summary(sub)['all']
        for k,pred in zip(['v11','v12'],[prior,new]):
            stats[split][k]['false']=sum(int(pred[0][i,c]>=.25) for i in ids for c in range(3) if c not in map(int,rows[i]['labels']))
    print(name,stats,flush=True)
    v1.write(B/(name+'.json'),dict(stats=stats,details=details))
    save_file(model.state_dict(),D/(name+'.safetensors'))
train([r for r in rows if r['split']=='train'],35)
evaluate('held')
train([r for r in rows if r['split']=='train' or r['source']=='manual'],25)
evaluate('box')

