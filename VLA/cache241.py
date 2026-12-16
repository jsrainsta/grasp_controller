from cache231 import *
from PIL import ImageEnhance
from observe24 import TARGETS
out=T/'V2.41_20261216'
doc=B.with_name(out.name)
out.mkdir(exist_ok=True);doc.mkdir(exist_ok=True)
photos=sorted((C/'vision_grasp_images/20261216').glob('*.jpg'))
logs={}
for f in (C/'controller_results').glob('*pipeline.json'):
    r=v1.read(f)
    for i,a in enumerate(r.get('active_observation',[])):
        if Path(a['image']) in photos:
            logs[photos.index(Path(a['image']))]=(f.stem,a,i)
rng=random.Random(241)
rows=[];buffers=[]
def put(im,r):
    b=io.BytesIO();im.save(b,'BMP');b.seek(0)
    buffers.append(b);rows.append(r)
# Top face clipped at the bottom, complete or clipped at the top.
for j in [0,1,7,8,13,14,15,16,17,18,22,23,25,31,36,37,41,43,50,51,56,57,59]:
    run,a,i=logs[j]
    label=2 if j in [0,16,17,18,22,23,25,31,36,59] else 1 if j in [13,14] else 0
    split='test' if j in [18,22,36,37,41,43,59,13,14,15] else 'val' if j in [50,51,8] else 'train'
    r=dict(path=str(photos[j]),frame=j,run=run,old=a['action'],target=TARGETS.index(a['target']),label=label,split=split,kind='today',after=bool(i))
    im=Image.open(photos[j]).convert('RGB')
    put(im,r)
    if split!='train':continue
    for k in range(14):
        dx=rng.randint(-76,76)
        dy=rng.randint(0,48) if label==2 else 0
        arr=np.pad(np.array(im),((48,0),(80,80),(0,0)),mode='edge')
        shifted=Image.fromarray(arr[48-dy:528-dy,80-dx:720-dx])
        put(ImageEnhance.Brightness(shifted).enhance(rng.uniform(.78,1.15)),dict(r,kind='variant'))
# Real camera training scenes with complete tops. Move the bottom just past the image boundary.
old=v1.read(DOC/'data.json')['rows']
for n,r in enumerate(old):
    if r['split']!='train' or len(r['labels'])!=1 or 'photo_' not in r['path']:continue
    c,b=next(iter(r['labels'].items()))
    if b[3]>461 or b[3]-b[1]<170:continue
    im=np.array(Image.open(r['path']).convert('RGB'))
    for label,dy in [(0,round(480-b[3])-rng.randint(6,17)),(2,round(480-b[3])+rng.randint(15,78))]:
        put(Image.fromarray(np.pad(im,((dy,0),(0,0),(0,0)),mode='edge')[:480]),dict(path=r['path'],label=label,target=int(c),kind='translated',split='train'))
v1.write(doc/'data.json',rows)
print(len(rows))
enc=GridEncoder(Path(v1.read(T/BOX_DIR/'evaluation.json')['base']),ROOT/'models/smolvlm2-4cde9d2')
torch.save(torch.cat([enc.features(buffers[i:i+8],relative=True).cpu() for i in range(0,len(rows),8)]),out/'new.pt')
