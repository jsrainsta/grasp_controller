from cache23 import *
from train_first_frame_v12 import GridEncoder
from PIL import Image
import hashlib,random,io
OUT=T/'V2.31_20261215'
DOC=B.with_name(OUT.name)

def collect():
    rows=v1.read(B/'frames.json')
    heads={}
    for f in sorted((C/'controller_results').glob('*pipeline.json')):
        r=v1.read(f)
        if (r.get('observation_retract') or {}).get('head_up_candidate_count') and r.get('observation_after_retract'):
            heads[Path(v1.read(Path(r['observation_after_retract']))['image']).name]=f.stem
    for r in rows:
        if r['source']=='manual':r['split']='train'
    for time,box in [('073929',[280,80,379,316]),('083317',[249,56,354,298])]:
        path=next((C/'vision_grasp_images/20261124').glob('photo_20261124_'+time+'*jpg'))
        rows.append(dict(path=str(path),split='test',labels={'0':box},source='head'))
    names={Path(r['path']).name for r in rows}
    hashes={hashlib.sha256(Path(r['path']).read_bytes()).hexdigest() for r in rows}
    dataset=C.parent/'yolo/dataset'
    for line in (dataset/'medicine-boxes.ndjson').read_text(encoding='utf8').splitlines()[1:]:
        item=json.loads(line)
        n=item['file']
        p=dataset/'compressed_640480_detect'/n
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        boxes=item.get('annotations',{}).get('boxes',[])
        if not boxes or n in names or digest in hashes:continue
        with Image.open(p) as photo:
            if photo.size!=(640,480):continue
        hashes.add(digest)
        labels={str(int(c)):[(x-w/2)*640,(y-h/2)*480,(x+w/2)*640,(y+h/2)*480] for c,x,y,w,h in boxes if c<3}
        split='train'
        if n.startswith(('photo_20261125','IMG_20261128_1452','IMG_20261128_1453','IMG_20261130_18234','IMG_20261116','IMG_20261201_105')):split='test'
        elif n.startswith(('photo_20261120','IMG_20261128_1450','IMG_20261128_1448','IMG_20261130_182338')):split='val'
        rows.append(dict(path=str(p),labels=labels,source='detect',split=split))
    for r in rows:r['head']=heads.get(Path(r['path']).name)
    return rows

def variants(rows):
    rng=random.Random(231)
    for i,r in enumerate(rows):
        if r['split']!='train' or not r['labels']:continue
        count=9 if r['source']=='manual' or r['head'] else 5 if len(r['labels'])>1 else 2
        for j in range(count):
            b=np.array(list(r['labels'].values()))
            s=rng.uniform(.78,1.1)
            low=-b[:,:2].min(0)*s
            high=np.array([640,480])-b[:,2:].max(0)*s
            shift=np.array([rng.uniform(a,z) for a,z in zip(low,high)])
            axis=j%2
            shift[axis]=rng.choice([low[axis]+rng.uniform(-20,34),high[axis]-rng.uniform(-20,34)])
            labels={k:np.clip(np.array(v)*s+np.tile(shift,2),0,[640,480]*2).tolist() for k,v in r['labels'].items()}
            yield dict(parent=i,s=s,shift=shift.tolist(),labels=labels)

def transform(r,rows):
    if 'parent' not in r:return r['path']
    s=r['s']; x,y=r['shift']
    with Image.open(rows[r['parent']]['path']) as im:
        data=np.array(im.convert('RGB'))
        padded=Image.fromarray(np.pad(data,((480,480),(640,640),(0,0)),mode='edge'))
        im=padded.transform((640,480),Image.Transform.AFFINE,(1/s,0,640-x/s,0,1/s,480-y/s),Image.Resampling.BILINEAR)
        buffer=io.BytesIO()
        im.save(buffer,format='BMP');buffer.seek(0)
        return buffer

if __name__=='__main__':
    DOC.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    rows=collect()
    aug=list(variants(rows))
    print(len(rows),len(aug))
    v1.write(DOC/'data.json',dict(rows=rows,aug=aug))
    enc=GridEncoder(Path(v1.read(T/BOX_DIR/'evaluation.json')['base']),ROOT/'models/smolvlm2-4cde9d2')
    grid=torch.load(D/'grid.pt',weights_only=True,map_location='cpu')
    parts=[grid[[r['idx'] for r in rows if 'idx' in r]]]
    todo=[r for r in rows if 'idx' not in r]+aug
    for i in range(0,len(todo),8):
        if i%160==0:print(i,len(todo))
        parts.append(enc.features([transform(r,rows) for r in todo[i:i+8]],relative=True).cpu())
    torch.save(torch.cat(parts),OUT/'grid.pt')
    print('done')
