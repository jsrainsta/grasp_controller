from fit_hover21 import *
from box_rim_geometry import face_corners

def hover_goal(top):
    goal=np.array(top)+[0,.6,30.]
    goal[0]-=np.clip(np.linalg.norm(goal[:2])-200,0,8)
    return goal
def search(image,q,box,target,level):
    gray=cv2.imdecode(np.fromfile(image,np.uint8),0)
    edges=cv2.Canny(cv2.createCLAHE(clipLimit=2.).apply(gray),22,65)
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    dims=medicine_by_id(target)['dimensions_cm']
    corners=face_corners(dims)*10
    f=np.linspace(.04,.96,24)[None,:,None]
    pts=(corners[:,None,:]*(1-f)+np.roll(corners,-1,axis=0)[:,None,:]*f).reshape(-1,3)
    T=pose(q)@mount
    base=predict(q,box,target,level)
    base[2]=level+dims[2]*10
    def measure(c):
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
        return np.minimum(err,6).reshape(len(c),4,24).mean(2)@[.2,.3,.2,.3]+.012*np.abs(c[:,2]-base[2])+.002*np.linalg.norm(c[:,:2]-base[:2],axis=1)
    c=np.array([[*base,0.]])
    for i in range(4):
        vals=([np.arange(-21,22,3),np.arange(-12,13,2),[-12,-8,-4,0,4,8],np.arange(-24,25,4)] if not i else
              [np.arange(-2,3)*scale/2**i for scale in [2,1.5,2,2]])
        offsets=np.stack(np.meshgrid(*vals),-1).reshape(-1,4)
        candidates=(c[:,None,:]+offsets).reshape(-1,4)
        costs=np.concatenate([measure(a) for a in np.array_split(candidates,1+len(candidates)//8000)])
        order=np.argsort(costs)
        if i==0:
            group=np.round(candidates[order,:3]/[5,5,5])
            pick=np.sort(np.unique(group,axis=0,return_index=True)[1])[:18]
            c=candidates[order[pick]]
        else:c=candidates[order[:12]]
    x,y,z,ang=c[0]
    return dict(top=[x,y,z],axis=[np.cos(np.radians(ang)),np.sin(np.radians(ang)),0.],cost=float(costs.min()))
if __name__=='__main__':
    d=read(DIR/'overview.json')
    rows=[]
    for r in d['items']:
        a=search(r['image'],r['state'],r['box'],r['target'],d['level'])
        rows.append(dict(**r,fit=a))
    save('spread.json',rows)
    for k in ('train','val','test'):
        b=[r for r in rows if r['split']==k]
        for key in ('top','label'):
            err=np.array([np.subtract(r['fit']['top'],r[key]) for r in b])
            if key=='label':err[:,2]+=30
            print(k,key,score(err),np.median(err,0),sum(np.linalg.norm(err,axis=1)<5))
