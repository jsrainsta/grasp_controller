from fit_hover21 import *
from box_rim_geometry import overview_rim
def rim(image,q,box,target,level):
    T=pose(q)@mount
    plane=np.diag([1.,-1.,-1.,1.])
    plane[2,3]=level/10
    x,y,u,v=box
    def accept(c):
        a,b=c.mean(0)
        return abs(a-(x+u)/2)<.3*(u-x) and abs(b-(y+v)/2)<.3*(v-y)
    gray=cv2.imdecode(np.fromfile(image,np.uint8),0)
    dims=medicine_by_id(target)['dimensions_cm']
    fit=overview_rim(gray,K,D,np.linalg.inv(T)@plane,dims,[],accept_face=accept)
    if not fit:return None
    world=T@fit[0]
    return dict(top=(10*world[:3,3]).tolist(),axis=world[:3,0].tolist(),pixels=fit[1]['corners_pixel'].tolist())
if __name__=='__main__':
    d=read(DIR/'overview.json')
    rows=[]
    for r in d['items']:
        a=rim(r['image'],r['state'],r['box'],r['target'],d['level'])
        if a:rows.append(dict(**r,rim=a))
        if len(rows)%10==0:save('rim_partial.json',rows)
    save('rim.json',rows)
    print(len(rows))
