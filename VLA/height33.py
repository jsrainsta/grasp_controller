from pathlib import Path
import json,numpy as np
D=Path(__file__).with_name('V3.3_20261218')
def estimate(sc,g,w=None):
 a=sc[g]
 if len(sc)!=2 or max(s['cost'] for s in sc.values())>1.5:return a['level'],None
 b=next(s for k,s in sc.items() if k!=g)
 if np.linalg.norm(np.subtract(a['top'][:2],b['top'][:2]))<35:return a['level'],None
 gap=abs(a['level']-b['level'])
 if gap>25 and abs(a['cost']-b['cost'])<.25:return a['level'],None
 pair=sorted([a,b],key=lambda s:s['cost'])
 z=pair[0]['level'] if gap>6 else np.mean([s['level'] for s in pair])
 x=np.array([1,(z+65)/25, (np.mean([s['cost'] for s in pair])-.8)*1.2,
             min(gap/10,1), min(gap/10,1)*(z+65)/25,
             (np.mean([s['top'][0] for s in pair])-205)/15])
 # A large disagreement with a clean rim gives little evidence for extrapolating the pair correction.
 if gap>6 and pair[0]['cost']<.5:return float(z),None
 return float(z+(np.clip(x@w,-6,6) if w is not None else 0)),x
if __name__=='__main__':
 data=json.loads((D/'pairs.json').read_text())
 features=[];targets=[]
 for r in data:
  if r['i'] in [14,15,25,27,34,35,37]:
   z,x=estimate(r['sc'],r['g'])
   for sample in [r]+[v for v in json.loads((D/'lighting.json').read_text()) if v['i']==r['i']]:
    z,x=estimate(sample['sc'],r['g'])
    if x is not None:
     features.append(x);targets.append(r['ref']-z)
 x=np.array(features)
 w=np.linalg.solve(x.T@x+.25*np.eye(x.shape[1]),x.T@targets)
 print(w)
 (D/'height.json').write_text(json.dumps(w.tolist()))
 for r in data:
  if r['ref'] and len(r['sc'])==2:
   z,_=estimate(r['sc'],r['g'],w)
   print(r['i'],round(r['old']-r['ref'],2),round(z-r['ref'],2))

def combine(old,new,keys):
    """Keep legacy proposals for isolated targets. Expand only corroborated pairs."""
    baseline=[]
    pair=[]
    for i,key in enumerate(keys):
        for predictions,out,threshold in ((old,baseline,.25),(new,pair,.4)):
            s=predictions['scores'][i]
            b=predictions['boxes'][i]
            if s>=threshold and np.isfinite(b).all() and b[2]>b[0] and b[3]>b[1]:
                out.append(dict(profile_id=key,box=b,score=s))
    if len(pair)!=2 or not baseline or any(old['scores'][keys.index(p['profile_id'])]<.08 for p in pair):
        return baseline
    if not {p['profile_id'] for p in baseline}.issubset(p['profile_id'] for p in pair):
        return baseline
    a,b=[p['box'] for p in pair]
    if min(a[2],b[2])-max(a[0],b[0])>.25*min(a[2]-a[0],b[2]-b[0]):
        return baseline
    for p in pair:
        original=np.array(old["boxes"][keys.index(p["profile_id"])])
        if np.isfinite(original).all() and np.max(np.abs(original-p["box"]))>60 and len(baseline)==2 and min(old['scores'][keys.index(t['profile_id'])] for t in pair)<.9:
            p["box"]=((original+p["box"])/2).tolist()
    return pair

def measure_pair(req,candidates,weights):
    from measure_support import measure,pose,mount
    image,q,key=req['image'],req['state'],req['target']
    a=measure(image,q,req['box'],key)
    if len(candidates)!=2 or min(p['score'] for p in candidates)<.4 or not any(p['profile_id']==key for p in candidates):
        return a
    other=next(p for p in candidates if p['profile_id']!=key)
    b=measure(image,q,other['box'],other['profile_id'])
    level,x=estimate({key:a,other['profile_id']:b},key,np.asarray(weights))
    if x is None and level==a['level']:
        return a
    delta=level-a['level']
    camera=(pose(q)@mount)[:3,3]*10
    ray=np.subtract(a['top'],camera)
    a['pair33']=dict(single_mm=a['level'],other=other['profile_id'],other_mm=b['level'],
                     other_cost=b['cost'],correction_mm=delta)
    a['top']=(a['top']+ray*(delta/ray[2])).tolist()
    a['level']=level
    return a
