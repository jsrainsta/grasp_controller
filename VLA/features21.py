"""Remove achromatic texture before SmolVLA feature extraction, both offline and online."""
from boardless21 import *
import os,torch
ROOT=Path(os.environ.get('GRASP_VLA_ROOT','E:/medicine_vla'))
OUT=ROOT/'training'/DIR.name
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HOME']=str(ROOT/'hf-cache')
def chroma(image):
    x=cv2.cvtColor(cv2.imdecode(np.fromfile(image,np.uint8),1),cv2.COLOR_BGR2RGB).astype(np.float32)
    span=np.ptp(x,axis=2,keepdims=True)
    return np.clip(127+(x-x.mean(2,keepdims=True))*np.clip((span-12)/24,0,1)*1.8,0,255).astype('uint8')
@torch.inference_mode()
def extract(enc,paths):
    x=torch.tensor(np.stack([chroma(f) for f in paths]),device='cuda').permute(0,3,1,2).float()/255
    imgs,_=enc.model.prepare_images({'observation.images.k210':x})
    emb=enc.vision.embed_image(imgs[0]).float()
    grid=emb.transpose(1,2).reshape(len(paths),-1,8,8)
    return torch.nn.functional.adaptive_avg_pool2d(grid,(4,4)).flatten(1).cpu().numpy()
if __name__=='__main__':
    from vla_v11_worker import Policy
    OUT.mkdir(exist_ok=True)
    p=Policy(ROOT/'training/V1.1_first_frame_20261210_run2',ROOT/'training/V1.0_20261210_refined',ROOT/'models/latest/smolvla-medarm',ROOT/'models/smolvlm2-4cde9d2',root=ROOT,versions=('1.4',))
    rows=read(DIR/'samples.json')
    paths=sorted(set(f for r in rows if r['task']>=2 for f in [r['image'],r.get('previous')] if f))
    features=np.concatenate([extract(p.encoder,paths[i:i+8]) for i in range(0,len(paths),8)])
    np.savez(OUT/'features.npz',paths=paths,x=features)
    print(features.shape,flush=True)
    boxes={r['image']:p.propose_v12(r['image'])['boxes'] for r in rows if r['task']==1}
    save('boxes.json',boxes)
    print(len(boxes))
