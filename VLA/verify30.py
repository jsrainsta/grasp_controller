from cache23 import *
from boardless21 import tcp
import numpy as np
H=B.with_name('V3.0_20261217')
p=policy('3.0')
out=[]
for f in sorted((C/'vision_grasp_images').glob('2026121[56]/*.jpg')):
    r=dict(stage='propose',image=str(f))
    a=p.process(r,'2.41')
    b=p.process(r,'3.0')
    out.append(dict(file=f.name,same=a==b))
print('same',sum(r['same'] for r in out),len(out))
v1.write(H/'boxes.json',out)
results=[]
for i,r in enumerate(v1.read(H/'samples.json')):
    if 'shift' in r or r['kind'] not in ('near','first'):continue
    pos=tcp(r['q'])
    if r['kind']=='first':
        a=p.process(dict(stage='bottle_first',image=r['file'],state=r['q'],tcp_mm=pos.tolist()),'3.0')
        results.append(dict(i=i,**a))
        if not a.get('scene'):continue
        top=np.array(a['scene']['top'])
        last=None;prev=np.zeros(3);context=None
    else:
        req=dict(stage='bottle_near',image=r['file'],height=pos[2]-top[2]+64,error=top[:2]-pos[:2],previous=prev,actual=pos-last if last is not None else np.zeros(3),context=context)
        a=p.process(req,'3.0')
        results.append(dict(i=i,**a,height=req['height'],error=req['error'].tolist()))
        context=a['context'];last=pos;prev=a['delta_mm']
v1.write(H/'real.json',results)
for text in ['请帮我把奥美拉唑拿过来','请帮我把左边的红什么软膏拿来','抓取右边的蓝色药盒','把那个药瓶拿过来','我要那个圆柱形的药','把阿昔洛伟乳膏拿过来','请把丁酸开头的乳膏夹起来','请取奥美拉什么胶囊']:
    print(text,p.process(dict(stage='bottle_language',instruction=text),'3.0'))
