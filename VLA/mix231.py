from cache231 import *
from PIL import ImageOps
data=v1.read(DOC/'data.json')
rows=data['rows']
rng=random.Random(1231)
singles=[[i for i,r in enumerate(rows) if r['split']=='train' and list(r['labels'])==[str(c)]] for c in range(3)]
bottles=[]
for line in (C.parent/'yolo/dataset/medicine-boxes.ndjson').read_text(encoding='utf8').splitlines()[1:]:
    item=json.loads(line)
    for c,x,y,w,h in item.get('annotations',{}).get('boxes',[]):
        if c==3 and any(r['split']=='train' and Path(r['path']).name==item['file'] for r in rows):
            bottles.append((item['file'],[(x-w/2)*640,(y-h/2)*480,(x+w/2)*640,(y+h/2)*480]))
def make(i):
    im=Image.new('RGB',(640,480))
    labels={}; parents=[]
    if i%6==0:
        n,b=rng.choice(bottles)
        with Image.open(C.parent/'yolo/dataset/compressed_640480_detect'/n) as src:
            obj=src.crop(b).convert('RGB')
        parents.append(n)
        w=rng.randint(100,260); h=min(440,round(w*obj.height/obj.width))
        im.paste(obj.resize((w,h)),(rng.randint(0,640-w),rng.randint(0,480-h)))
    else:
        cls=rng.sample([0,1,2],2) if i%3==1 else rng.sample([1,2],2)
        for j,c in enumerate(cls):
            index=rng.choice(singles[c]);parents.append(index)
            r=rows[index]
            with Image.open(r['path']) as src:
                obj=src.crop(r['labels'][str(c)]).convert('RGB')
            obj=obj.rotate(90*rng.randrange(4),expand=True)
            obj=ImageOps.contain(obj,(rng.randint(185,310),rng.randint(220,440)))
            w,h=obj.size
            x=j*320+rng.randint(0,320-w);y=rng.randint(0,480-h)
            im.paste(obj,(x,y))
            labels[str(c)]=[x,y,x+w,y+h]
    a=np.array(im)
    empty=(a==0).all(2)
    a[empty]=rng.randint(25,230)
    buf=io.BytesIO();Image.fromarray(a).save(buf,format='BMP');buf.seek(0)
    return buf,dict(labels=labels,parents=parents)
enc=GridEncoder(Path(v1.read(T/BOX_DIR/'evaluation.json')['base']),ROOT/'models/smolvlm2-4cde9d2')
parts=[];mix=[]
for i in range(0,720,8):
    batch,labels=zip(*(make(j) for j in range(i,i+8)))
    mix.extend(labels)
    parts.append(enc.features(batch,relative=True).cpu())
    if i%160==0:print(i)
v1.write(DOC/'mix.json',mix)
torch.save(torch.cat(parts),OUT/'mix.pt')
