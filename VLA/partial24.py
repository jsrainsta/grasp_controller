from cache231 import *
import json,pathlib
P=pathlib.Path
def read(p):return json.loads(P(p).read_text(encoding='utf8'))
pairs=[]
for f in sorted(P('k210_camera/controller_results').glob('*pipeline.json')):
 r=read(f);a=r.get('observation_retract') or {}
 if a and not r.get('observation_after_retract'):
  pairs.append(read(a['source_observation'])['image'])

folder=T/'V2.4_20261215'
doc=B.with_name(folder.name)
existing={r['path'] for r in read(doc/'samples.json')}
more=[dict(path=p,kind='partial',target=0,label=1 if '_20261124_' in p or '_20261126_' in p else 2,split='train') for p in pairs if p not in existing]
v1.write(doc/'partial.json',more)
enc=GridEncoder(Path(v1.read(T/BOX_DIR/'evaluation.json')['base']),ROOT/'models/smolvlm2-4cde9d2')
torch.save(torch.cat([enc.features([r['path'] for r in more[i:i+6]],relative=True).cpu() for i in range(0,len(more),6)]),folder/'partial.pt')
print(len(more))
