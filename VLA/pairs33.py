from pathlib import Path
import numpy as np,json,cv2
from measure_support import measure
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).with_name('V3.3_20261218')
read=lambda p:json.loads(p.read_text(encoding='utf8'))
V=read(D/'vision.json')
idx=read(D/'index.json')
keys=['med_003','erythromycin','hydrocortisone_butyrate']
def run(i):
 im,p=idx[i];r=read(D.parents[1]/'k210_camera/controller_results'/p)
 f=r['observations'][0];q=f['state']
 g=next(c for c,t in enumerate(['阿昔','红霉','丁酸']) if t in r['instruction'])
 a=V['after'][i]
 sc={}
 for c,s in enumerate(a['scores']):
  if s<.25:continue
  b=a['boxes'][c];sc[str(c)]=measure(im,q,b,keys[c])
 ref=r.get('support_reference_cm')
 old=(r.get('height_retry') or {}).get('level_mm',r.get('measured_support_cm',0)*10 or None)
 return dict(i=i,ref=ref*10 if ref else None,old=old,g=str(g),state=q,sc=sc)
if __name__=='__main__':
 cv2.setNumThreads(1)
 with ThreadPoolExecutor(5) as pool:rows=list(pool.map(run,range(14,len(idx))))
 (D/'pairs.json').write_text(json.dumps(rows))
