from cache23 import *
from train_smolvla_language_v116 import representations
import random,io
from PIL import Image,ImageEnhance
O=T/'V3.0_20261217'
H=B.with_name(O.name)
O.mkdir(exist_ok=True);H.mkdir(exist_ok=True)
rng=random.Random(30)
rows=[]
for i,line in enumerate((C.parent/'yolo/dataset/medicine-boxes.ndjson').read_text(encoding='utf8').splitlines()[1:]):
    a=json.loads(line)
    b=next((b for b in a.get('annotations',{}).get('boxes',[]) if b[0]==3),None)
    xy=None
    if b:
        _,x,y,w,h=b
        xy=[640*(x-w/2),480*(y-h/2),640*(x+w/2),480*(y+h/2)]
    rows.append(dict(file=str(C.parent/'yolo/dataset/compressed_640480_detect'/a['file']),box=xy,test=i%5==0,kind='phone',multi=len(a.get('annotations',{}).get('boxes',[]))>1))
for f in sorted((C/'controller_results').glob('*pipeline.json')):
    r=v1.read(f)
    if r.get('type')!='bottle_grasp_trial':continue
    for i,o in enumerate(a for a in r['observations'] if a.get('visual')):
        sel=o['visual']['selected']
        row=dict(file=o['capture']['image_path'],run=f.name,test=r['started_at'].startswith('2026-12-07'),kind='near' if i else 'first',box=o['target']['xyxy'],center=sel['center_px'],axes=sel['axes_px'],q=list(o['after']['joint_median'].values()),board=o['T_base_board_cm'],tcp=o['tcp_board_cm'],axis=sel['axis_board_xy_cm'],hover=(r.get('hover_plan') or {}).get('hover_height_cm'))
        if i:row['decision']=r['decisions'][i-1]
        rows.append(row)
for f in sorted((C/'vision_grasp_images').glob('2026121[56]/*.jpg')):
    rows.append(dict(file=str(f),test=True,kind='negative',box=None))
for r in rows.copy():
    if r['kind'] not in ('first','phone') or not r['box']:continue
    for j in range((2 if r['kind']=='first' else 0) if r['test'] else (32 if r['kind']=='first' else 10)):
        a,b,c,d=r['box']
        dx=rng.randint(int(-a*.85),int((640-c)*.85))
        label=j%4
        dy=round(-b-(d-b)*rng.uniform(.15,.5)) if label==0 else round(480-d+(d-b)*rng.uniform(.15,.5)) if label==1 else rng.randint(int(-b*.8),int((480-d)*.8))
        rows.append(dict(r,box=[a+dx,b+dy,c+dx,d+dy],shift=[dx,dy],gain=rng.uniform(.8,1.18),view=[1,2,0,0][label]))
v1.write(H/'samples.json',rows)
print(len(rows))
p=policy('2.41')
def image(r):
    im=Image.open(r['file']).convert('RGB').resize((640,480))
    if 'shift' in r:
        x,y=r['shift']
        im=Image.fromarray(np.pad(np.array(im),((max(y,0),max(-y,0)),(max(x,0),max(-x,0)),(0,0)),mode='edge')[max(-y,0):max(-y,0)+480,max(-x,0):max(-x,0)+640])
        im=ImageEnhance.Brightness(im).enhance(r['gain'])
    b=io.BytesIO();im.save(b,'BMP');b.seek(0);return b
with torch.inference_mode():
    pos=['奥美拉唑','药瓶','瓶装药','奥美拉唑肠溶胶囊','那个圆柱形的药','奥美拉什么胶囊','奥美拉挫','瓶子','左边的药瓶','右边那瓶药']
    neg=['阿昔洛韦乳膏','红霉素软膏','丁酸氢化可的松乳膏','蓝色的药盒','红梅素','阿西什么维','那个药盒','丁酸开头的乳膏','未知药品','阿莫西林']
    pairs=[(a+b+c,int(b in pos)) for b in pos+neg for a,c in [('请抓取',''),('把','拿过来'),('帮我夹一下',''),('',''),('请你帮我把','夹起来')]]
    pairs.extend([(x,int(i<5)) for i,x in enumerate(['拿瓶药给我','请取奥美拉唑胶囊','帮忙夹一下白色药瓶','把奥美那个胶囊递过来','抓一下圆柱状的瓶子','拿一下红霉素','夹阿昔洛伟','把绿色药盒拿过来','给我丁酸乳膏','抓取右边那盒药'])])
    torch.save((pairs,representations(p.encoder.vision.vlm,p.tokenizer,[x for x,y in pairs]).cpu()),O/'lang.pt')
    grids=[]
    for i in range(0,len(rows),8):
        grids.append(p.encoder.features([image(a) for a in rows[i:i+8]],relative=True).cpu())
        if i%160==0:print(i)
    torch.save(torch.cat(grids),O/'grid.pt')
