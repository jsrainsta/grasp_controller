from train_v20 import *
from spatial22 import NAME,Direct22
from vla_v11_worker import Policy
from unittest.mock import patch
from v20_policy import PHASES

def metrics(rows,results,phases):
    pairs=Counter((r['phase'],phases.index(p['phase'])) for r,p in zip(rows,results,strict=True))
    return dict(hits=sum(pairs[i,i] for i in range(4)),matrix=[[pairs[i,j] for j in range(4)] for i in range(4)],
                error=float(np.mean([np.linalg.norm(np.subtract(r['label'],p['delta_mm'])) for r,p in zip(rows,results)])))

if __name__=='__main__':
    d=BACK.parent/NAME
    rows=[r for r in v1.read(d/'samples.json') if r['split']=='test']
    import vla_v11_worker
    p=Policy(T/'V1.1_first_frame_20261210_run2',T/'V1.0_20261210_refined',ROOT/'models/latest/smolvla-medarm',ROOT/'models/smolvlm2-4cde9d2',root=ROOT,versions=('2.2',))
    if not isinstance(p.direct22,Direct22):p.direct22=Direct22(p.encoder,T)
    phases=['align_horizontally','descend_small_step','ready_for_closure_check','observation_unreliable']
    results={}
    with patch('policy21.Policy21.near',side_effect=AssertionError):
        for mode in ['normal','shuffle','no_state','no_expert']:
            if mode=='no_expert':
                def remove_expert(module,args):
                    return (torch.zeros_like(args[0]),*args[1:])
                p.direct22.head.register_forward_pre_hook(remove_expert)
            predictions=[]
            for i,r in enumerate(rows):
                image=rows[(i+19)%len(rows)]['image'] if mode=='shuffle' else r['image']
                state=[380,497,156,310,600,500] if mode=='no_state' else r['state']
                pred=p.process(dict(stage='near',image=image,state=state,instruction=r['instruction']),'2.2')
                predictions.append(dict(image=image,**pred))
            results[mode]=metrics(rows,predictions,phases)
            if mode=='normal':
                results['expert']=metrics(rows,[x['expert_only'] for x in predictions],PHASES)
                v1.write(d/'predictions.json',predictions)
            print(mode,results[mode],flush=True)
            v1.write(d/'results.json',results)
