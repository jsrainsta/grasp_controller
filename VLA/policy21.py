from near21 import *
from edge21 import refine
from verify21 import evidence

class Policy21:
    def __init__(self,enc,path):
        self.enc=enc
        self.action=net().cuda().eval()
        self.action.load_state_dict(torch.load(path/'guard.pt',weights_only=True,map_location='cuda'))
        self.weights={}
        for key in ('vision','guard'):
            with np.load(path/(key+'.npz')) as f:self.weights[key]=dict(f)
    @torch.inference_mode()
    def near(self,r):
        image,q,target=r['image'],r['state'],r['target']
        basis,d=feature(q,r['scene'])
        edge,cost=refine(image,q,target,basis,d)
        w=self.weights['vision']
        d=d+(extract(self.enc,[image])[0]-w['mean'])@w['coef']+w['bias']
        w=self.weights['guard']
        d+=w['alpha']*(edge+w['bias']-d)
        inputs=torch.tensor(d[None],device='cuda',dtype=torch.float32)
        inputs[:,:2].abs_()
        out=self.action(vec(inputs))[0].cpu().numpy()
        delta=out[:3]*6
        delta[:2]*=np.sign(d[:2])
        return dict(phase=('align_horizontally','descend_small_step','ready_for_closure_check','observation_unreliable')[out[3:].argmax()],
                    delta_mm=(basis.T@delta).tolist(),remaining_local_mm=d.tolist(),edge_cost=cost)
    def hover(self,r):
        if r.get("measure_support"):
            from measure_support import measure
            scene=measure(r["image"],r["state"],r["box"],r["target"])
            return dict(scene=scene,goal=[*hover_goal(scene["top"]),-65.])
        level=r.get('level_mm')
        if level is None:level=read(DIR/'overview.json')['level']
        scene=search(r['image'],r['state'],r['box'],r['target'],level)
        return dict(scene=scene,goal=[*hover_goal(scene['top']),-65.])

