from policy21 import Policy21,torch,cv2,np
from near21 import feature,extract,vec

class Direct21(Policy21):
    @torch.inference_mode()
    def near(self,r,expert):
        if r.get("raw"):
            return direct_action(expert,r,"raw")
        try:
            result=super().near(r)
        except (cv2.error, ArithmeticError, np.linalg.LinAlgError) as exc:
            return self.without_edges(r,str(exc))
        if not 0 <= result["edge_cost"] <= 1.5:
            return self.without_edges(r,str(result["edge_cost"]))
        return dict(result,candidate="hybrid21")

    def without_edges(self,r,detail):
        basis,d=feature(r["state"],r["scene"])
        w=self.weights["vision"]
        d=d+(extract(self.enc,[r["image"]])[0]-w["mean"])@w["coef"]+w["bias"]
        inputs=torch.tensor(d[None],device="cuda",dtype=torch.float32)
        inputs[:,:2].abs_()
        out=self.action(vec(inputs))[0].cpu().numpy()
        delta=out[:3]*6
        delta[:2]*=np.sign(d[:2])
        return dict(phase=("align_horizontally","descend_small_step","ready_for_closure_check","observation_unreliable")[out[3:].argmax()],
                    delta_mm=(basis.T@delta).tolist(),remaining_local_mm=d.tolist(),
                    candidate="vision_without_edges21",edge_detail=detail)

def direct_action(expert,r,reason,detail=None):
    pred=expert.infer(2,scene=None,image=r["image"],state=r["state"],
                      instruction=r["instruction"])
    phase={"align":"align_horizontally","descend":"descend_small_step",
           "close_check":"ready_for_closure_check","review":"observation_unreliable"}
    return dict(pred,phase=phase[pred["phase"]],candidate="smolvla_direct21",
                reason=reason,edge_detail=detail)

