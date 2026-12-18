import pathlib,collections,json,csv,statistics
from pathlib import Path
root=Path('k210_camera/controller_results')
rows=[]
for p in sorted(root.glob('*pipeline.json')):
 r=json.loads(p.read_text(encoding='utf8'))
 fs=[f for f in r.get('observations',[]) if 'close_score' in (f.get('bottle_action') or f.get('proposal') or {})]
 if not fs or Path(fs[0]['image']).parent.name not in ('20261216','20261217','20261218'):continue
 b=bool(r.get('bottle'))
 for i,f in enumerate(fs):
  a=f.get('bottle_action') or f['proposal']
  h=f['height_mm'] if b else a['height_mm']
  q=a['close_score']
  x,y=f['xy_to_axis_mm'] if b else ('','')
  ok=(10<=h<=30 and max(abs(x),abs(y))<=5) if b else None
  n=fs[i+1] if i+1<len(fs) else {}
  na=n.get('bottle_action') or n.get('proposal') or {}
  next_h=n.get('height_mm',na.get('height_mm'))
  close=any(c['purpose']=='close' for c in r['commands'])
  rows.append(dict(day=Path(f['image']).parent.name,run=p.stem[:6].upper(),v=r['vla_version'],kind='瓶' if b else '盒',name=r['target']['id'],step=i,h=h,x=x,y=y,ok=ok,q=q,phase=a.get('phase',''),dz=f.get('requested_mm',a.get('delta_mm',[0]*3))[2],next_h=next_h,change=next_h-h if n else None,next_q=na.get('close_score'),close=close and not n,ever=close,result=r['status'],image=Path(f['image']).name))
def stats(label,l):
 s=[x['q'] for x in l]
 print(label,len(l),len(set(x['run'] for x in l)),[sum(lo<=v<hi for v in s) for lo,hi in zip([0,.1,.5,.8,.9],[.1,.5,.8,.9,2])],round(statistics.median(s),4) if s else '',sum(x['close'] for x in l))
B=[r for r in rows if r['kind']=='瓶']
A=[r for r in rows if r['kind']=='盒']
for x in A:
 if x['q']>=.8 and not x['close']:
  r=json.loads(next(root.glob(x['run'].lower()+'*pipeline.json')).read_text(encoding='utf8'))
  print(x['run'],round(x['h'],1),round(x['q'],3),str(r.get('error'))[:55])
for l in [A,B]:
 print('runs',len(set(x['run'] for x in l)),sum(x['close'] for x in l))
 for v in sorted(set(r['v'] for r in l)):
  w=[r for r in l if r['v']==v]
  print(v,len(set(x['run'] for x in w if x['result']=='vla24_lifted')))
for sign in [1,-1]:
 stats(sign,[x for x in B if x['ok'] and x['y']*sign>0])
for x in B:
 if x['ok'] and x['q']<.9:print(x['run'],x['step'],x['next_q'])
for l in [A,B]:
 print('images',len(set(x['image'] for x in l)))
import collections
print(collections.Counter((x['v'],x['ever']) for x in rows if x['step']==0))
for t in [.9,.85,.8,.7,.65,.6,.5,.35]:
 first={}
 for x in B:
  if x['ok'] and x['q']>=t:first.setdefault(x['run'],x)
 print(t,len(first),[x['run'] for x in first.values() if not x['close']])
with open('output/close_scores_20261216_18.csv','w',encoding='utf-8-sig',newline='') as fp:
 w=csv.writer(fp)
 w.writerow('日期 流水号前缀 版本 包装 目标编号 近图序号 高度mm 瓶轴X误差mm 瓶轴Y误差mm 药瓶位置高度均通过 闭爪得分 模型阶段 模型Z建议mm 下一帧高度mm 高度变化mm 下一帧得分 本帧后发出闭爪 本轮发出闭爪 本轮状态 原图'.split())
 for r in sorted(rows,key=lambda x:(x['day'],x['run'],x['step'])):w.writerow([r['day'],'run_'+r['run'].lower(),*list(r.values())[2:]])

