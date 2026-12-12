"""Local offline multi-task adaptation. No controller or camera calls."""
import os
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file
from v20_policy import DIR, v1, NAMES, SCALE, CENTER, TASKS, encode, expert, trainable
from vla_versions import BOX_DIR,HOVER_DIR,NEAR_DIR
from grasp_approach_policy import approach_decision

ROOT=Path(os.getenv('GRASP_VLA_ROOT','E:/medicine_vla'))
T=ROOT/'training'
OUT=T/DIR
BACK=Path(__file__).with_name(DIR)
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HOME']=str(ROOT/'hf-cache')
templates=['抓取{}','帮我把{}拿过来','请夹起{}','取一盒{}','给我{}','麻烦递一下{}','请把{}带到我这里']


def rows():
    result=[]
    def add(task,image,target,state,split,label,**kw):
        if target not in v1.TARGETS[:3] or not Path(image).is_file():return
        i=v1.TARGETS.index(target)
        split='val' if split=='validation' else split
        prompt=templates[len(result)%5 if split=='train' else 5 if split=='val' else 6].format(NAMES[i])
        result.append(dict(task=task,image=image,target=target,state=state,split=split,label=label,
                           instruction=prompt,**kw))
    for r in v1.read(T/BOX_DIR/'dataset_manifest.json'):
        for k,b in r['labels'].items():
            x,y,u,w=b
            add(0,r['path'],v1.TARGETS[int(k)],[500]*6,r['split'],[(x+u)/2,(y+w)/2,0],box=b,multi=r['count']>1)
    d=v1.read(BACK.parent/HOVER_DIR/'evaluation.json')
    for s in ['train','validation','test','live_replay']:
        for r in d[s] if s=='train' else d[s]['rows']:
            q=r.get('state') or v1.read(Path(r['source']))['observations'][0]['state']
            add(1,r['image'],r['target'],q,'test' if s=='live_replay' else s,r['reference'][:3],group=s)
    for r in v1.read(BACK.parent/NEAR_DIR/'samples.json'):
        log=v1.read(v1.REPORTS/r['file'])
        v=log['observations'][r['index']]['visual']
        tcp=np.array(v['tcp_board_cm'])
        obj=np.array(v['T_board_object'])
        dec=approach_decision(tcp,obj,{'version':'adaptive','adaptive_pitch_search':True,
             'grasp_region':log['grasp_region'],'maximum_near_step_cm':3.2})
        phase=dec['phase']
        delta=np.array(r['delta'])
        up=np.array(r['up'])
        lateral=delta-up*(delta@up)
        if dec['ready']:stage=2; action=np.zeros(3)
        elif phase.startswith('raise') or delta@up>=0:stage=3; action=np.zeros(3)
        elif phase.startswith('horizontal'):
            stage=0
            action=lateral*min(1.,6/max(np.linalg.norm(lateral),.1))
        else:
            stage=1
            action=up*max(-10.,float(delta@up)*.5)
        add(2,r['image'],r['target'],r['state'],r['split'],action.tolist(),phase=stage,
            remaining=r['delta'],episode=r['file'])
    for r in v1.read(T/'V1.0_20261210_refined/dataset_manifest.json'):
        if r['task']=='lift':
            add(3,r['image'],r['target'],r['state'],r['split'],r['label'])
        if r['task']=='verify':
            add(4,r['image'],r['target'],r['state'],r['split'],[0]*3,held=r['label'],previous=r['previous'])
    # Keep related observations within one partition, prioritising held-out dates.
    import hashlib
    owner={}
    for r in result:
        paths=[r['image']]+([r['previous']] if r.get('previous') else [])
        r['ids']=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths]
        if r.get('episode'):r['ids'].append(r['episode'])
    while True:
        changed=False
        for r in result:
            for key in r['ids']:
                rank=max(('train','val','test').index(r['split']),owner.get(key,0))
                if owner.get(key)!=rank or r['split']!=('train','val','test')[rank]:changed=True
                owner[key]=rank
                r['split']=('train','val','test')[rank]
        if not changed:break
    return result


def extract():
    from train_first_frame_v12 import GridEncoder
    OUT.mkdir(exist_ok=True)
    BACK.mkdir(exist_ok=True)
    data=rows()
    print(Counter((r['task'],r['split']) for r in data),flush=True)
    v1.write(OUT/'samples.json',data)
    v1.write(BACK/'samples.json',data)
    meta=v1.read(T/'V1.1_first_frame_20261210_run2/evaluation.json')
    enc=GridEncoder(Path(meta['base']),Path(meta['backbone']))
    print([n for n,p in enc.model.model.named_parameters() if trainable(n)],flush=True)
    with torch.no_grad():
        for i in range(0,len(data),8):
            batch=data[i:i+8]
            pad,kv=encode(enc,batch)
            if i==0:print(pad.shape,kv[0]['key_states'].shape,expert(enc.model.model,pad,kv).shape,flush=True)
            cache=torch.stack([torch.stack([layer['key_states'],layer['value_states']]) for layer in kv.values()])
            torch.save((pad.cpu(),cache.half().cpu()),OUT/f'cache{i}.pt')
            if i%128==0:print(i,flush=True)
    print('encoded',len(data),flush=True)


if __name__=='__main__':extract()

