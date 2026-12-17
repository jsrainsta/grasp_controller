"""No scene board or height input. Fit a horizontal, 32 mm cap in base coordinates."""
import numpy as np
import cv2
from boardless21 import K,D,pose,mount

def estimate(image,q,pred):
    _,x,y,u,v,cx,cy,size,_=pred
    gray=cv2.imdecode(np.fromfile(image,np.uint8),0)
    if gray is None or gray.shape!=(480,640) or not 45<size<260:
        raise ValueError("药瓶图像或瓶盖直径异常")
    T=pose(q)@mount
    cam=T[:3,3]*10
    def ray(px):
        return np.c_[cv2.undistortPoints(np.asarray(px,float).reshape(-1,1,2),K,D).reshape(-1,2),np.ones(len(px))]@T[:3,:3].T
    # Seek a closed ring of gradients, with only local search around the learned center.
    angle=np.arange(80)*np.pi/40
    circle=np.stack([16*np.cos(angle),16*np.sin(angle),np.zeros(80)],1)
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),18,55)
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    def points(c):
        dirs=ray(c[:,:2])
        return cam+dirs*((c[:,2:3]-cam[2])/dirs[:,2:3])
    def project(X):
        pc=(X-cam)@T[:3,:3]
        return cv2.projectPoints(pc.reshape(-1,3),np.zeros(3),np.zeros(3),K,D)[0].reshape(len(X),-1,2)
    c=np.array([[cx,cy,cam[2]+ray([[cx,cy]])[0,2]*K[0,0]*32/size]])
    for j,step in enumerate([6,2,.65,.22]):
        a=np.arange(-5,6) if not j else np.arange(-2,3)
        offsets=np.stack(np.meshgrid(a,a,a),-1).reshape(-1,3)*step
        cand=(c[:,None,:]+offsets).reshape(-1,3)
        uv=project(points(cand)[:,None,:]+circle).astype('f')
        err=cv2.remap(dist,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=12)
        cost=np.minimum(err,7).mean(1)+.006*np.linalg.norm(cand[:,:2]-[cx,cy],axis=1)
        c=cand[np.argsort(cost)[:16]]
    top=points(c)[0]
    ring=project(top[None,None,:]+circle)[0]
    return dict(measurement='cap_geometry_v1',top=top.tolist(),cost=float(np.min(cost)),ring=ring.tolist(),center=ring.mean(0).tolist(),support_mm=float(top[2]-64))
