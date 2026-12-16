from boardless21 import cv2, np, pose, mount, K, D
from grasp_medicine import medicine_by_id

from box_rim_geometry import face_corners

# Median camera Z bias on the 76 historical training views (see replay_support).
Z_CORRECTION_MM = 1.75

def measure(image,q,box,target):
    """Estimate absolute support Z without an input height or a board."""
    scene = _fit(image,q,box,target,40,110)
    if scene["cost"] > 1.5:
        # Faint outer edges may disappear on pale boxes in reflected light.
        weak = _fit(image,q,box,target,22,65)
        if weak["cost"] < scene["cost"]:
            scene = weak
    scene["raw_level_mm"] = scene["level"]
    scene["top"][2] += Z_CORRECTION_MM
    scene["level"] += Z_CORRECTION_MM
    return scene

def _fit(image,q,box,target,low,high):
    gray=cv2.imdecode(np.fromfile(image,np.uint8),0)
    if gray is None or gray.shape!=(480,640):raise ValueError("测高需要 640×480 首图")
    edges=cv2.Canny(cv2.createCLAHE(clipLimit=2.).apply(gray),low,high)
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    dims=medicine_by_id(target)['dimensions_cm']
    corners=face_corners(dims)*10
    f=np.linspace(.04,.96,24)[None,:,None]
    pts=(corners[:,None,:]*(1-f)+np.roll(corners,-1,axis=0)[:,None,:]*f).reshape(-1,3)
    T=pose(q)@mount
    def rank(c):
        ang=np.radians(c[:,3:4])
        x,y=pts[:,:2].T
        u=c[:,0:1]+np.cos(ang)*x-np.sin(ang)*y
        v=c[:,1:2]+np.sin(ang)*x+np.cos(ang)*y
        w=c[:,2:3]-.015*(u-c[:,0:1])-.022*(v-c[:,1:2])
        pc=(np.stack([u,v,w],2)-10*T[:3,3])@T[:3,:3]
        a,b=(pc[:,:,:2]/pc[:,:,2:]).transpose(2,0,1)
        r=a*a+b*b
        k,l,p,h,m=D.ravel()[:5]
        g=1+r*(k+r*(l+r*m))
        px=(a*g+2*p*a*b+h*(r+2*a*a))*K[0,0]+K[0,2]
        py=(b*g+2*h*a*b+p*(r+2*b*b))*K[1,1]+K[1,2]
        err=cv2.remap(dist,px.astype('f'),py.astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=10)
        # Allow a partial end when the detector reaches the image boundary.
        if bottom>440:
            err[py>=479]=1.3
        costs=np.minimum(err,6).reshape(len(c),4,24).mean(2)
        if details:return costs
        extent=np.abs(py.min(1)-by)+np.abs(np.minimum(480,py.max(1))-bottom)
        return costs.mean(1)+.009*extent+.002*np.linalg.norm(c[:,:2]-center(c[:,2]),axis=1)
    def center(z):
        return camera[:2]+(z[:,None]-camera[2])*direction[:2]/direction[2]
    camera=10*T[:3,3]
    x,by,u,v=box;bottom=v
    pt=np.array([[(x+u)/2,by+.455*(v-by)]],float)
    direction=T[:3,:3]@np.r_[cv2.undistortPoints(pt,K,D).reshape(2),1]
    details=False
    zs=camera[2]-np.arange(101,234,6)
    c=np.c_[center(zs),zs,np.zeros(len(zs))]
    for i in range(4):
        vals=([np.arange(-21,22,3),np.arange(-16,17,2),[0],np.arange(-16,17,4)] if not i else
              [np.arange(-2,3)*scale/2**i for scale in [2,1.5,3,2]])
        offsets=np.stack(np.meshgrid(*vals),-1).reshape(-1,4)
        candidates=(c[:,None,:]+offsets).reshape(-1,4)
        costs=np.concatenate([rank(a) for a in np.array_split(candidates,1+len(candidates)//4000)])
        order=np.argsort(costs)
        group=np.round(candidates[order,:3]/[4,4,4])
        pick=np.sort(np.unique(group,axis=0,return_index=True)[1])[:32 if not i else 15]
        c=candidates[order[pick]]
    x,y,z,ang=c[0]
    details=True
    return dict(edge_thresholds=[low,high],measurement='box_geometry_v1',top=[x,y,z],level=z-dims[2]*10,edges=rank(c[:1])[0].tolist(),angle=ang,axis=[np.cos(np.radians(ang)),np.sin(np.radians(ang)),0.],cost=float(rank(c[:1]).mean()))
