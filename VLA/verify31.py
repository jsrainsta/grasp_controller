from cache23 import *
H=B.with_name('V3.1_20261217')
p=policy('3.1')
out=[]
for i,r in enumerate(v1.read(H/'ensemble.json')['rows']):
    if r['split']!='test':continue
    req={k:r[k] for k in ('image','state','target','box','start','instruction')}
    bottle='bottle' in r['target']
    req.update(stage='bottle_first' if bottle else 'hover',tcp_mm=r['start'])
    a=p.process(req,'3.1')
    assert 'action31' in a
    same=p.process(dict(image=r['image'],stage='propose'),'3.0')==p.process(dict(image=r['image'],stage='propose'),'3.1')
    out.append(dict(i=i,action=a['action31'],same=same,diff=float(np.max(np.abs(np.subtract(a['action31'],r['action']))))))
    print(i,out[-1]['diff'],same)
v1.write(H/'verify.json',out)
