from train_v20 import *
from vla_v11_worker import Policy
from vla_versions import BOX_DIR
import json
D=T/'V2.3_20261215'
B=Path(__file__).with_name(D.name)
C=B.parents[1]/'k210_camera'
files=sorted((C/'vision_grasp_images/20261215').glob('*.jpg'))
def sessions():
    for f in sorted((C/'controller_results').glob('*pipeline.json')):
        r=v1.read(f)
        obs=r.get('observations',[])
        if obs and Path(obs[0].get('image','')) in files:
            yield files.index(Path(obs[0]['image'])),r
def policy(version):
    return Policy(T/'V1.1_first_frame_20261210_run2',T/'V1.0_20261210_refined',ROOT/'models/latest/smolvla-medarm',ROOT/'models/smolvlm2-4cde9d2',root=ROOT,versions=(version,))
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    B.mkdir(exist_ok=True)
    p=policy('2.2')
    rows=v1.read(T/BOX_DIR/'dataset_manifest.json')
    paths=[r['path'] for r in rows]+list(map(str,files))
    print(len(paths))
    with torch.inference_mode():
        if not (D/'grid.pt').exists():
            grid=torch.cat([p.encoder.features(paths[i:i+6],relative=True) for i in range(0,len(paths),6)])
            torch.save(grid.cpu(),D/'grid.pt')
        print('grid ready')
        near=v1.read(B.parent/'V2.2_20261215_native/samples.json')
        for i,r in sessions():
            if r.get('support_z_cm') is None:continue
            for o in r['observations']:
                if o['stage']=='near':
                    near.append(dict(task=2,image=o['image'],instruction=r['instruction'],state=o['state'],episode=i,target=r['target']['id'],support=r['support_z_cm']))
        results=[]
        for i in range(0,len(near),4):
            pad,kv=encode(p.encoder,near[i:i+4])
            a=expert(p.direct22.m,pad,kv)
            results.extend(p.direct22.head(a,None,None).cpu().tolist())
        for r,a in zip(near,results):r['features']=a
        v1.write(B/'near.json',near)
        print(len(near))
