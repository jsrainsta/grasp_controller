"""Offline production worker checks. Re-run only saved images, no hardware."""
import os
os.environ['HF_HUB_OFFLINE']='1'
from train_near_v14 import ROOT, OUT, v1
from vla_v11_worker import Policy
from train_hover_v13 import HOVER_DIR, metrics, errors
import numpy as np


def main():
    p=Policy(ROOT/'training/V1.1_first_frame_20261210_run2',ROOT/'training/V1.0_20261210_refined',
             ROOT/'models/latest/smolvla-medarm',ROOT/'models/smolvlm2-4cde9d2',
             root=ROOT,versions=('1.3','1.4'))
    result={}
    for row in v1.read(OUT/'evaluation.json')['replay']:
        req=dict(stage='near_action',image=row['image'],target=row['target'],state=row['state'],
                 top_mm=row['top'],up=row['up'],index=0)
        a=p.process(req,'1.4')
        b=p.process(dict(req,index=2),'1.4')
        assert a==b
        result.setdefault('near_diff',[]).append(float(np.linalg.norm(np.array(a['remaining_mm'])-row['pred'])))
    print('near max diff',max(result['near_diff']),flush=True)
    data=v1.read(OUT.parent/HOVER_DIR/'evaluation.json')
    for key in ('validation','test','live_replay'):
        group=data[key]['rows']
        poses=[]
        for r in group:
            req=dict(stage='propose',image=r['image'])
            a=p.process(req,'1.3')
            b=p.process(req,'1.4')
            assert a==b
            box=next((item['box'] for item in a['boxes'] if item['profile_id']==r['target']),None)
            if not box:
                print('missing',r['target'],a,flush=True)
                continue
            start=r.get('start')
            if start is None:
                log=v1.read(v1.local(r['source']))
                state=log['observations'][0]['before']['joint_median']
                start=v1.xyz_pitch([state[str(i)] for i in range(1,7)],np.array([-.84068807,-1.04867801,-1.92142276]))
            req.update(stage='hover',top_mm=r['top'],up=r['up'],box=box,target=r['target'],start=start,
                       state=r.get('state') or log['observations'][0]['state'])
            a=p.process(req,'1.3')
            b=p.process(req,'1.4')
            assert a==b
            poses.append(dict(r,old=a['goal']))
        err=errors(poses)
        result[key]=dict(total=len(group),**metrics(err),within5=int((np.linalg.norm(err,axis=1)<=5).sum()),
                         within10=int((np.linalg.norm(err,axis=1)<=10).sum()),max_mm=float(np.linalg.norm(err,axis=1).max()))
        print(key,result[key],flush=True)
        v1.write(OUT/'worker_check.json',result)


if __name__=='__main__':
    main()
