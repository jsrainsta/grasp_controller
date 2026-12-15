from cache231 import *
from collections import Counter
import json,pathlib
P=pathlib.Path
def read(p):return json.loads(P(p).read_text(encoding='utf8'))
pairs=[]
for f in sorted(P('k210_camera/controller_results').glob('*pipeline.json')):
 r=read(f);a=r.get('observation_retract') or {}
 if a and r.get('observation_after_retract'):
  ob=read(a['source_observation']);aft=read(r['observation_after_retract'])
  pairs.append([ob['image'],aft['image'],a,f.stem,r.get('grasp_confirmed')])

DEST=T/'V2.4_20261215'
HERE=B.with_name(DEST.name)
ids=['med_003','erythromycin','hydrocortisone_butyrate']
def dataset():
    rows=v1.read(DOC/'data.json')['rows']
    rng=random.Random(242)
    result=[]
    excluded={n for x,y,*_ in pairs for n in (x,y)}
    for i,r in enumerate(rows):
        if r['path'] in excluded:continue
        labels=r['labels']
        def add(c,y,rect=None,kind='original'):
            result.append(dict(path=r['path'],index=i,target=c,label=y,crop=rect,kind=kind,split=r['split']))
        for c in range(3):
            if str(c) not in labels:
                if rng.random()<.28:add(c,3)
                continue
            x,t,u,b=labels[str(c)]
            if t>5 and b<475:add(c,0)
            if t<3 or b>477 or b-t<95:continue
            for direction in (1,2):
                cut=round((b-t)*rng.uniform(.1,.48))
                rect=[0,round(t+cut),640,480] if direction==1 else [0,0,640,round(b-cut)]
                if rect[3]-rect[1]<165:continue
                add(c,direction,rect,'crop')
                for other,(_,t2,_,b2) in labels.items():
                    if int(other)!=c and t2>rect[1]+6 and b2<rect[3]-6:add(int(other),0,rect,'other')
        if labels and min(v[1] for v in labels.values())>20 and max(v[3] for v in labels.values())<460:
            for c,(_,t,_,b) in labels.items():
                add(int(c),0,[0,int(t)-rng.randint(6,19),640,int(b)+rng.randint(6,19)],'tight')
    for i,(x,y,a,f,success) in enumerate(pairs):
        if not a.get('measured_joints'):continue
        direction=2 if a['planned_retraction_cm']>1.5 else 1
        split='test' if i in [0,2,18,1,11,15,20,14] else 'val' if i in [3,4,5,8,10] else 'train'
        for j,path in enumerate((x,y)):
            if j and i in [8,16,17,22,25]:continue
            result.append(dict(path=path,target=int(i==14),label=0 if j else direction,kind='after' if j else 'before',
                split=split,pair=i,run=f,confirmed=success,start=a['start_joints'],end=a['measured_joints'],
                motion=[a.get('requested_pitch_change_deg'),a['planned_retraction_cm'],a.get('requested_rise_cm')]))
    return result

def image(r):
    if not r.get('crop'):return r['path']
    with Image.open(r['path']) as im:
        img=im.convert('RGB').crop(r['crop']).resize((640,480),Image.Resampling.BILINEAR)
    b=io.BytesIO();img.save(b,format='BMP');b.seek(0)
    return b

if __name__=='__main__':
    DEST.mkdir(exist_ok=True);HERE.mkdir(exist_ok=True)
    data=dataset()
    print(Counter((r['split'],r['kind']) for r in data))
    v1.write(HERE/'samples.json',data)
    enc=GridEncoder(Path(v1.read(T/BOX_DIR/'evaluation.json')['base']),ROOT/'models/smolvlm2-4cde9d2')
    g=torch.load(OUT/'grid.pt',weights_only=True,map_location='cpu')
    saved={}
    todo=[]
    for i,r in enumerate(data):
        if r['kind']=='original':saved[i]=g[r['index']]
        else:todo.append(i)
    for i in range(0,len(todo),8):
        sub=todo[i:i+8]
        for k,x in zip(sub,enc.features([image(data[j]) for j in sub],relative=True).cpu()):saved[k]=x
        if i%240==0:print(i,len(todo))
    torch.save(torch.stack([saved[i] for i in range(len(data))]),DEST/'observe.pt')
