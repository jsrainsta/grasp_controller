"""Offline V3.3 first view training, versioned output, no hardware."""
import os,json,io,sys
from pathlib import Path
root=Path('E:/medicine_vla')
os.environ.update(HF_HUB_OFFLINE='1',HF_HOME=str(root/'hf-cache'),TRANSFORMERS_OFFLINE='1')
import numpy as np,cv2,torch
from train_first_frame_v12 import GridEncoder,Dense,annotations,decode,v1,load_file,save_file
T=root/'training'
D=Path(__file__).with_name('V3.3_20261218')
O=T/D.name
P=T/'V2.31_20261215'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
index=read(D/'index.json')
def cache():
 O.mkdir(exist_ok=True)
 enc=GridEncoder(Path(read(T/'V1.2_first_frame_20261211_relative/evaluation.json')['base']),root/'models/smolvlm2-4cde9d2')
 files=[p for p,_ in index]
 parts=[]
 for i in range(0,len(files),8):
  parts.append(enc.features(files[i:i+8],relative=True).cpu())
 torch.save(torch.cat(parts),O/'initial.pt')
 print('cached',len(files))
if __name__=='__main__' and 'cache' in sys.argv:cache()
# Manual rectangles on 144x108 review tiles, in class order.
labels={}
def group(ids,**boxes):
 for i in ids:
  labels[i]={str('arh'.index(k)):(np.array(v)*640/144).round().tolist() for k,v in boxes.items()}
group([0],h=[44,16,75,90],r=[91,17,122,86])
group([1],h=[38,8,68,87],r=[85,9,118,80])
group([10,11],h=[65,10,93,84])
group([12,13],r=[67,8,95,74])
group([14],r=[28,7,62,81],h=[86,3,125,82])
group([15,16],r=[35,10,65,85],h=[86,4,126,84])
group([17],r=[14,10,60,89],h=[82,9,118,93])
group([18,19,21,22,23,24],h=[64,8,94,87])
group([25],h=[30,9,59,88],r=[87,10,127,85])
group([26],h=[30,9,61,82],r=[95,10,132,85])
group([27],a=[36,22,65,92],r=[82,17,117,90])
group([28,29],a=[36,21,66,92],r=[78,9,111,73])
group([30,31,32,33],a=[43,22,66,81],r=[76,23,99,81])
group([34,35,36],a=[40,27,64,85],r=[73,27,101,85])
group([37,38],a=[35,25,60,84],r=[69,25,98,84])
group([39,40],a=[30,35,56,97],r=[66,34,94,96])
group([41],r=[31,4,57,79],h=[80,2,122,80])
group([42,43],r=[23,9,57,85],h=[80,5,113,85])
group([44],r=[30,4,60,79],h=[88,3,121,88])
train=[0,10,12,14,15,18,25,27,34,35,36]
val=[1,17,37,38]
test=[28,29,30,31,32,33,39,40,41,42,43,44]
def augment():
 from PIL import Image
 rng=np.random.default_rng(18)
 enc=GridEncoder(Path(read(T/'V1.2_first_frame_20261211_relative/evaluation.json')['base']),root/'models/smolvlm2-4cde9d2')
 parts=[];aug=[];batch=[]
 for i in train:
  photo=cv2.imread(index[i][0])
  for j in range(32):
   s=rng.uniform(.76,1.06)
   boxes=np.array(list(labels[i].values()))
   lo=-boxes[:,:2].min(0)*s;hi=[640,480]-boxes[:,2:].max(0)*s
   x,y=rng.uniform(lo,np.maximum(lo,hi))
   im=cv2.warpAffine(photo,np.float32([[s,0,x],[0,s,y]]),(640,480),borderMode=cv2.BORDER_REPLICATE)
   if j%2:
    # Background distractor cut from non-medicine packaging / texture in training frames.
    u,v=rng.integers([0,0],[540,350])
    if all(u+100<l or u>r or v+110<t or v>b for l,t,r,b in boxes*s+[x,y,x,y]):
     im[v:v+110,u:u+100]=cv2.resize(photo[10:120,520:620],(100,110))
   gain=rng.uniform(.62,1.33)*rng.uniform(.87,1.1,3)
   im=np.clip(im*gain+rng.uniform(-12,14),0,255).astype('uint8')
   if j%3==0:cv2.ellipse(im,(int(x+s*boxes[0,0]+40),int(rng.integers(80,400))),(14,64),-15,0,360,(248,248,248),-1)
   aug.append(dict(parent=i,labels={k:(np.array(b)*s+[x,y,x,y]).tolist() for k,b in labels[i].items()}))
   batch.append(io.BytesIO(cv2.imencode('.bmp',im)[1].tobytes()))
   if len(batch)==8:
    parts.append(enc.features(batch,relative=True).cpu());batch=[]
  print(i,len(aug))
 torch.save(torch.cat(parts),O/'aug.pt')
 (O/'aug.json').write_text(json.dumps(aug))
if __name__=='__main__' and 'augment' in sys.argv:augment()
def fit():
 torch.manual_seed(3318)
 torch.set_num_threads(2)
 load=lambda p:torch.load(p,weights_only=True,map_location='cpu')
 old=read(D.parent/P.name/'data.json')['rows']
 X=load(P/'grid.pt')[:len(old)]
 recent=load(O/'initial.pt')
 aug=read(O/'aug.json')
 grid=torch.cat([X,recent,load(O/'aug.pt')]).cuda()
 m=Dense(grid.shape[1]).cuda()
 m.load_state_dict(load_file(P/'mix.safetensors'))
 rows=old+[dict(labels=labels.get(i,{})) for i in range(len(index))]+aug
 off=len(old)
 ids=[i for i,r in enumerate(old) if r['split']=='train']+[off+i for i in train]*4+list(range(off+len(index),len(grid)))
 heat,l=annotations([rows[i] for i in ids])
 y=torch.zeros(len(ids),3,4,8,8,device='cuda')
 for i,c,v,u,b in l:y[i,c,:,v,u]=torch.tensor(b-[(u+.5)/8,(v+.5)/8]*2,device='cuda')
 @torch.no_grad()
 def predict(ix):
  a,b=decode(m(grid[ix]),relative=True)
  return [{'scores':s.tolist(),'boxes':p.tolist()} for s,p in zip(a,b)]
 def evalset(ix,pred):
  n=hit=fp=0;errors=[]
  for i,item in zip(ix,pred):
   for c,(s,b) in enumerate(zip(item['scores'],item['boxes'])):
    ref=rows[i]['labels'].get(str(c))
    if ref is None:fp+=int(s>=.25);continue
    n+=1
    if s<.25:continue
    b=np.array(b);a=np.array(ref)
    inter=np.maximum(0,np.minimum(b[2:],a[2:])-np.maximum(b[:2],a[:2])).prod()
    hit+=int(inter/max(1,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter)>=.5)
    errors.append(np.linalg.norm((a-b).reshape(2,2).mean(0)))
  return [n,hit,fp,round(float(np.mean(errors)),2)]
 vi=[i for i,r in enumerate(old) if r['split']=='val']
 ti=[i for i,r in enumerate(old) if r['split']=='test']
 vi2=[off+i for i in val]
 ti2=[off+i for i in test]
 opt=torch.optim.AdamW(m.parameters(),lr=.00012)
 best=-1e6;hist=[]
 for epoch in range(31):
  if epoch:
   for ix in torch.randperm(len(ids),device='cuda').split(48):
    h=heat[ix];out=m(grid[[ids[i] for i in ix.tolist()]])
    loss=torch.nn.functional.binary_cross_entropy_with_logits(out[:,:,0],h,weight=1+19*h)+3*((out[:,:,1:]-y[ix]).square()*h[:,:,None]).sum()/h.sum().clamp_min(1)
    opt.zero_grad();loss.backward();opt.step()
  metrics=[evalset(v,predict(v)) for v in (vi,vi2)]
  score=sum((h-.6*f)/n-.002*e for n,h,f,e in metrics)
  hist.append(metrics)
  if epoch==0:base={k:evalset(v,predict(v)) for k,v in [('old',ti),('new',ti2)]};before=predict(list(range(off,off+len(index))))
  if score>best:
   print(epoch,metrics);best=score;chosen=epoch
   save_file(m.state_dict(),O/'box.safetensors')
 m.load_state_dict(load_file(O/'box.safetensors'))
 after=predict(list(range(off,off+len(index))))
 result=dict(base=base,epoch=chosen,hist=hist,old=evalset(ti,predict(ti)),new=evalset(ti2,predict(ti2)),n=len(ids))
 print(base,result['old'],result['new'])
 (D/'vision.json').write_text(json.dumps(dict(result,before=before,after=after,labels=labels,train=train,val=val,test=test)))
if __name__=='__main__' and 'fit' in sys.argv:fit()
