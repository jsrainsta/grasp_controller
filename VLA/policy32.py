import json
import numpy as np
import torch
from safetensors.torch import load_file
from bottle30 import vision, decode
from motion32 import predict_z


def select(old, first, second):
    if not np.isfinite([old, first, second]).all():
        raise ValueError("药瓶视觉输出无效")
    # Keep established retake decisions. Require agreement to rescue a miss.
    if old[0]>=.1 and (old[-1]!=0 or old[0]>=.5):
        return old
    if first[-1]!=second[-1] or np.linalg.norm(np.subtract(first[5:7],second[5:7]))>45:
        return old
    avg=np.mean([first,second],axis=0).tolist()
    if avg[0]<max(.1,old[0]) or (old[0]>=.1 and avg[-1]!=old[-1]):
        return old
    return avg


class Adapt32:
    def __init__(self,folder,width):
        self.heads=[]
        for epoch in (10,19):
            model=vision(width).cuda().eval()
            model.load_state_dict(load_file(folder/f'vision{epoch}.safetensors'))
            self.heads.append(model)
        self.w=json.loads((folder/'motion.json').read_text())
        if not np.isfinite([*self.w['z'],self.w['bottle'],*np.ravel(self.w['xy'])]).all():
            raise ValueError("V3.2 动作权重无效")

    @torch.inference_mode()
    def first(self,p,r):
        from cap30 import estimate
        grid=p.encoder.features([r['image']],relative=True)
        predictions=[decode(m(grid))[0].tolist() for m in [p.bottle.det,*self.heads]]
        pred=select(*predictions)
        view=['READY','LOOK_UP','LOOK_DOWN'][int(pred[-1])] if pred[0]>=.1 else 'NOT_FOUND'
        result=dict(prediction=pred,view=view,heads32=predictions)
        if view!='READY':return result
        scene=estimate(r['image'],r['state'],pred)
        a=p.hover31.predict(p,r,scene,pred[1:5],'omeprazole_bottle',r['tcp_mm'])
        action=np.array(a['action31'])
        action[:2]=np.r_[1.,action[:2]]@self.w['xy']
        result.update(scene=scene,action31=a['action31'],action32=action.tolist(),
                      hover_mm=np.add(scene['top'],action[:3]).tolist(),pitch_deg=float(action[3]))
        return result

    def near(self,answer,stage):
        delta=list(answer['delta_mm'])
        if delta[2]>=0:return answer
        if stage=='near':
            if answer['phase'] not in ('align_horizontally','descend_small_step'):return answer
            delta[2]=predict_z(self.w,answer['height_mm'],answer['target_height_mm'],delta[2])
            if delta[2]==0:
                return dict(answer,phase='observation_unreliable',original_delta_mm=answer['delta_mm'],
                            delta_mm=delta,reason32='已到目标高度但模型仍建议下降，原地复核')
        else:
            delta[2]*=max(0.,min(1.,self.w['bottle']))
        return dict(answer,delta_mm=delta,original_delta_mm=answer['delta_mm'])
