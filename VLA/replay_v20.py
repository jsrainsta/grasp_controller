"""Offline test using the actual local model, without opening the arm or camera."""
from fit_v20 import *
from vla_v11_worker import Policy

@torch.no_grad()
def main():
    p=Policy(T/'V1.1_first_frame_20261210_run2',T/'V1.0_20261210_refined',ROOT/'models/latest/smolvla-medarm',ROOT/'models/smolvlm2-4cde9d2',root=ROOT,versions=('1.4','2.0'))
    rows=[r for r in v1.read(BACK/'samples.json') if r['split']=='test']
    results={}
    for mode in ('original','paraphrase','shuffle','constant'):
        data=copy.deepcopy(rows)
        if mode=='shuffle':
            for j in range(5):
                group=[r for r in data if r['task']==j]
                imgs=[r['image'] for r in group]
                for r,img in zip(group,imgs[7%len(group):]+imgs[:7%len(group)]):r['image']=img
        if mode=='paraphrase':
            for r in data:r['instruction']='能帮我拿一下'+NAMES[v1.TARGETS.index(r['target'])]+'吗'
        if mode=='constant':
            for r in data:r['instruction']='抓取药盒'
        pred=[]
        for i in range(0,len(data),8):
            batch=data[i:i+8]
            pad,kv=encode(p.encoder,batch)
            raw=expert(p.v20.m,pad,kv)
            pred.extend(p.v20.adapter(raw,context(kv,pad),[r['task'] for r in batch]).cpu().numpy())
        scores,detail=stats(data,pred,'test')
        print(mode,scores,flush=True)
        results[mode]=dict(scores=scores,rows=detail)
        v1.write(BACK/'replay.json',results)
    for j,stage in enumerate(('select','hover','near_action','trial_lift','trial_verify')):
        r=next(r for r in rows if r['task']==j)
        if j==1:
            print('hover',p.v20.infer(1,image=r['image'],instruction=r['instruction'],state=r['state']))
        elif j==2:print('unrefined',p.v20.infer(2,image=r['image'],instruction=r['instruction'],state=r['state']))
        else:print(stage,p.process(dict(r,stage=stage),'2.0'))
if __name__=='__main__':main()
