from cache23 import policy,T,C,torch,Path,json
from PIL import Image,ImageEnhance
import io, random
O=T/'V3.2_20261217'
H=Path(__file__).with_name(O.name)
old=H.with_name('V3.0_20261217')
def read(f):return json.loads(f.read_text(encoding='utf8'))
def image(r):
    im=Image.open(r['file']).convert('RGB')
    if 'warp' not in r:return r['file']
    a,b,k,g=r['warp']
    im=im.transform((640,480),Image.Transform.AFFINE,(1/k,0,-a/k,0,1/k,-b/k),Image.Resampling.BILINEAR,fillcolor=im.getpixel((12,44)))
    im=ImageEnhance.Brightness(im).enhance(g)
    f=io.BytesIO();im.save(f,'BMP');f.seek(0);return f
def samples():
    rng=random.Random(32)
    rows=[]
    caps=read(old/'caps.json')
    for r in read(old/'samples.json'):
        if r['kind']!='first' or 'shift' in r:continue
        x,y,u,v=r['box'];cx,cy,size=caps[Path(r['file']).name]
        for i in range(32 if r['test'] else 48):
            k=rng.uniform(.82,1.1)
            a=rng.uniform(8,640-(u-x)*k-8)-x*k
            view=[0,0,1,2][i%4]
            b=(rng.uniform(5,480-(v-y)*k-5)-y*k if view==0 else
               -y*k-rng.uniform(38,90) if view==1 else 480-v*k+rng.uniform(38,90))
            rows.append(dict(file=r['file'],test=r['test'],view=view,warp=[a,b,k,rng.uniform(.72,1.22)],
                box=[x*k+a,y*k+b,u*k+a,v*k+b],cap=[cx*k+a,cy*k+b,size*k]))
    for f in sorted((C/'vision_grasp_images/20261217').glob('*.jpg')):
        rows.append(dict(file=str(f),test=True))
    return rows
if __name__=='__main__':
    O.mkdir(exist_ok=True);H.mkdir(exist_ok=True)
    rows=samples()
    (H/'extra.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
    p=policy('3.1')
    grids=[]
    with torch.inference_mode():
        for i in range(0,len(rows),6):
            grids.append(p.encoder.features([image(r) for r in rows[i:i+6]],relative=True).cpu())
            if i%120==0:print(i,len(rows))
    torch.save(torch.cat(grids),O/'extra.pt')
