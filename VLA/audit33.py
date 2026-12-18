"""Offline height audit in mm, grouped by source photo."""
from height33 import *
def read(name):
    return json.loads((D/(name+'.json')).read_text())
train={14,15,25,27,34,35,37}
rows={r['i']:r for r in read('pairs') if r['ref'] and len(r['sc'])==2}
replay={r['i']:r for r in read('replay')}
def summary(ids):
    for group in ['old','new']:
        e=[abs((rows[i]['old'] if group=='old' else replay[i]['scene']['level'])-rows[i]['ref']) for i in ids]
        print(group,len(ids),int(np.sum(np.array(e)<=3)),round(np.mean(e),2),round(max(e),2))
for ids in [list(rows),rows.keys()-train,*[[i for i,r in rows.items() if round(r['ref'])==h] for h in [-44,-54,-94]]]:
    summary(ids)
for gain in [.72,1.18]:
    err=[]
    for v in read('lighting'):
        if v['gain']==gain and v['i'] not in train:
            r=rows[v['i']]
            err.append(abs(estimate(v['sc'],r['g'],read('height'))[0]-r['ref']))
    print(gain,len(err),sum(e<=3 for e in err),np.mean(err))
lines=['| 照片编号 | 用于拟合高度 | 参考台面 mm | 3.2 偏差 mm | 3.3 偏差 mm |','|---|---|---:|---:|---:|']
for i,r in rows.items():
    lines.append(f"| {i} | {'是' if i in train else '否'} | {r['ref']:.1f} | {r['old']-r['ref']:+.2f} | {replay[i]['scene']['level']-r['ref']:+.2f} |")
(D/'errors.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
