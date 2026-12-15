from boardless21 import *
from box_rim_geometry import face_corners
from grasp_medicine import medicine_by_id
origin=10*np.array(read(CAM/'calibration_boards/grasp_tcp_hover_candidate_20261105.json')['center_camera_cm'])
def refine(image,q,target,basis,d):
    gray=cv2.imdecode(np.fromfile(image,np.uint8),0)
    edge=cv2.Canny(cv2.createCLAHE(clipLimit=2.).apply(gray),22,65)
    dist=cv2.distanceTransform(255-edge,cv2.DIST_L2,3)
    r=(pose(q)@mount)[:3,:3]
    corners=face_corners(medicine_by_id(target)['dimensions_cm'])*10
    f=np.linspace(.04,.96,32)[None,:,None]
    points=(corners[:,None,:]*(1-f)+np.roll(corners,-1,axis=0)[:,None,:]*f).reshape(-1,3)
    points[:,2]=5
    def cost(c):
        theta=np.radians(c[:,3:4])
        x,y,z=points.T
        xx=np.cos(theta)*x-np.sin(theta)*y
        yy=np.sin(theta)*x+np.cos(theta)*y
        coords=np.stack([xx,yy,z-.015*xx-.022*yy],2)+c[:,None,:3]
        pc=(coords@basis)@r+origin
        pixels=cv2.projectPoints(pc.reshape(-1,3),np.zeros(3),np.zeros(3),K,D)[0].astype('f').reshape(len(c),4,32,2)
        u,v=pixels.reshape(len(c),128,2).transpose(2,0,1)
        e=cv2.remap(dist,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=6).reshape(len(c),4,32)
        visible=(pixels[:,:,:,0]>4)&(pixels[:,:,:,0]<636)&(pixels[:,:,:,1]>4)&(pixels[:,:,:,1]<476)
        n=visible.sum(2)
        side=(np.minimum(e,5)*visible).sum(2)/n.clip(1)
        use=n>8
        return (side*use).sum(1)/use.sum(1).clip(1)+5*(~use[:,[0,2]].all(1))+.15*(~use[:,[1,3]].any(1))+.02*np.linalg.norm(c[:,:3]-d,axis=1)
    c=np.r_[d,0][None]
    for size in [1,.5,.25]:
        vals=[np.arange(-6,7,2),np.arange(-4,5,1),np.arange(-6,7,2),[-4,0,4]] if size==1 else [np.arange(-1,2)*m*size for m in [2,1,2,3]]
        candidates=(c[:,None,:]+np.stack(np.meshgrid(*vals),-1).reshape(-1,4)).reshape(-1,4)
        scores=cost(candidates)
        c=candidates[np.argsort(scores)[:5]]
    return c[0,:3],float(scores.min())
if __name__=='__main__':
    from near21 import feature
    rows=read(DIR/'near_data.json')
    for j,r in enumerate(rows):
        basis,d=feature(r['state'],r['scene'])
        z,c=refine(r['image'],r['state'],r['target'],basis,d)
        r.update(edge=z.tolist(),cost=c)
        if j%100==0:print(j,flush=True)
    save('edges.json',rows)
    for split in ['val','test']:
        print(split,score(np.stack([np.subtract(r['edge'],feature(r['state'],r['scene'])[0]@r['remaining']) for r in rows if r['split']==split])))
