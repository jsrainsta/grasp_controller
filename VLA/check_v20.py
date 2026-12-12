from train_v20 import *
from vla_v11_worker import Policy
from near_v14 import movement

@torch.no_grad()
def main():
    p=Policy(T/'V1.1_first_frame_20261210_run2',T/'V1.0_20261210_refined',ROOT/'models/latest/smolvla-medarm',ROOT/'models/smolvlm2-4cde9d2',root=ROOT,versions=('1.4','2.0'))
    result=[]
    for r in v1.read(BACK/'local.json')['rows']:
        scene=v1.read(v1.local(v1.read(v1.REPORTS/r['episode'])['source']))
        req=dict(r,stage='near_action',length_axis=scene['geometry']['selected']['length_axis_base'],top_mm=(np.array(r['top'])*10).tolist())
        new=p.process(req,'2.0')
        prev=p.process(req,'1.4')
        result.append(dict(image=r['image'],new=new,old=prev,
           deviation=float(np.linalg.norm(np.subtract(r['prediction']['delta_mm'],new['delta_mm']))),
           same=new['phase']==r['prediction']['phase']))
    print('max deviation',max(r['deviation'] for r in result),sum(r['same'] for r in result),flush=True)
    v1.write(BACK/'worker.json',result)
    r=next(r for r in v1.read(BACK/'samples.json') if r.get('group')=='test' and r['split']=='test')
    import train_first_frame_v11 as old
    r['target']=old.MEDICINES[v1.TARGETS.index(r['target'])]
    boxes=p.process(dict(r,stage='propose'),'2.0')['boxes']
    print(boxes)
    ref=next(a for a in v1.read(BACK.parent/HOVER_DIR/'evaluation.json')['test']['rows'] if a['image']==r['image'])
    print(p.process(dict(r,stage='hover',box=boxes[0]['box'],start=ref['start'],top_mm=ref['top'],up=ref['up']),'2.0'))
    for j,stage in [(0,'select'),(3,'trial_lift'),(4,'trial_verify')]:
        row=next(row for row in v1.read(BACK/'samples.json') if row['task']==j and row['split']=='test')
        print(stage,p.process(dict(row,stage=stage),'2.0'))
    a=[r for r in v1.read(BACK/'local.json')['rows']]
    for mode in ('rephrase','shuffle','no_expert'):
        if mode=='no_expert':
            def mute(module,inputs):
                x=inputs[0].clone()
                x[:,:11]=0
                return (x,)
            hook=p.v20.refiner.register_forward_pre_hook(mute)
        pred=[]
        for i,r in enumerate(a):
            scene=v1.read(v1.local(v1.read(v1.REPORTS/r['episode'])['source']))
            req=dict(r,stage='near_action',length_axis=scene['geometry']['selected']['length_axis_base'],top_mm=(np.array(r['top'])*10).tolist())
            if mode=='rephrase':req['instruction']='能帮我拿一下'+NAMES[v1.TARGETS.index(r['target'])]+'吗'
            if mode=='shuffle':req['image']=a[(i+7)%len(a)]['image']
            pred.append(p.process(req,'2.0'))
        v1.write(BACK/(mode+'.json'),pred)
        if mode=='no_expert':hook.remove()
if __name__=='__main__':main()
