from cache24 import *
rng=random.Random(2402)
samples=v1.read(HERE/'samples.json')
rows=v1.read(DOC/'data.json')['rows']
pool={c:[r for r in rows if r['split']=='train' and list(r['labels'])==[str(c)] and r['labels'][str(c)][1]>6 and r['labels'][str(c)][3]<474] for c in range(3)}
def render(i):
    if i<480:
        canvas=Image.new('RGB',(640,480),(rng.randint(30,220),)*3)
        labels=[]
        for j,c in enumerate(rng.sample(range(3),2)):
            r=rng.choice(pool[c])
            with Image.open(r['path']) as im:
                obj=im.convert('RGB').crop(r['labels'][str(c)])
            if obj.width>obj.height:obj=obj.rotate(90,expand=True)
            h=rng.randint(250,406);w=min(275,int(obj.width*h/obj.height))
            y=0 if (i+j)%2 else 1+i//2%2
            cut=rng.randint(8,h//3)
            t=rng.randint(8,470-h) if not y else -cut if y==1 else 480-h+cut
            canvas.paste(obj.resize((w,h)),(j*320+rng.randint(0,320-w),t))
            labels.append(dict(path=r['path'],target=c,label=y))
    else:
        c=(i%3 if i%2 else 0)
        r=rng.choice(pool[c])
        l,t,u,b=r['labels'][str(c)]
        shift=int(480-b)+rng.randint(4,50)
        with Image.open(r['path']) as im:
            arr=np.array(im.convert('RGB'))
            canvas=Image.fromarray(np.pad(arr,((shift,0),(0,0),(0,0)),mode='edge')[:480])
        labels=[dict(path=r['path'],target=c,label=2)]
    b=io.BytesIO();canvas.save(b,format='BMP');b.seek(0)
    return b,labels
enc=GridEncoder(Path(v1.read(T/BOX_DIR/'evaluation.json')['base']),ROOT/'models/smolvlm2-4cde9d2')
grids=[];extra=[]
for i in range(0,640,8):
    batch,labels=zip(*(render(j) for j in range(i,i+8)))
    for k,(g,ls) in enumerate(zip(enc.features(batch,relative=True).cpu(),labels)):
        grids.append(g)
        extra.extend(dict(**r,split='train',kind='mixed',grid=i+k) for r in ls)
    if i%160==0:print(i)
torch.save(torch.stack(grids),DEST/'extra.pt')
v1.write(HERE/'extra.json',extra)
