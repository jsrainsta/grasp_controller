from boardless21 import *
def evidence(before,after):
    a,b=[cv2.imdecode(np.fromfile(p,np.uint8),1) for p in (before,after)]
    gray=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in (a,b)]
    y,x=np.indices(a.shape[:2])
    colored=(np.ptp(a,axis=2)>40)&(x>120)&(x<520)&(y<420)
    bg=((x<100)|(x>540))&(y<390)
    def flow(mask):
        p=cv2.goodFeaturesToTrack(gray[0],150,.01,6,mask=mask.astype('uint8'))
        if p is None:return None,None
        q,ok,_=cv2.calcOpticalFlowPyrLK(*gray,p,None)
        back,ok2,_=cv2.calcOpticalFlowPyrLK(gray[1],gray[0],q,None)
        good=(ok.ravel()>0)&(ok2.ravel()>0)&(np.linalg.norm((back-p)[:,0],axis=1)<1.5)
        delta=np.linalg.norm((q-p)[good,0],axis=1)
        if len(delta)<6:return None,None
        mat,inliers=cv2.estimateAffinePartial2D(p[good],q[good])
        scale=float(np.linalg.norm(mat[:,0])) if mat is not None and inliers.sum()>=6 else None
        return float(np.median(delta)),scale
    (obj,scale),(background,bscale)=flow(colored),flow(bg)
    good=scale is not None and bscale is not None and .95<scale<1.05 and bscale<scale-.04
    sift=cv2.SIFT_create()
    (k1,d1),(k2,d2)=[sift.detectAndCompute(g,None) for g in gray]
    ratio=None
    count=0
    if d1 is not None and d2 is not None and len(d2)>1:
        pairs=[(k1[m.queryIdx].pt,k2[m.trainIdx].pt) for m,n in cv2.BFMatcher().knnMatch(d1,d2,k=2)
               if m.distance<.75*n.distance and 175<k1[m.queryIdx].pt[0]<465 and k1[m.queryIdx].pt[1]<400]
        if len(pairs)>=6:
            mat,mask=cv2.estimateAffinePartial2D(*np.array(pairs,dtype='f').transpose(1,0,2).copy())
            if mat is not None:
                count=int(mask.sum())
                if count>=6:ratio=float(np.linalg.norm(mat[:,0]))
    return dict(confirmed=good,object_px=obj,background_px=background,scale=scale,bscale=bscale,print_scale=ratio,points=count)
if __name__=='__main__':
    rows=[]
    for r in read(DIR/'samples.json'):
        if r['task']==4:
            e=evidence(r['previous'],r['image'])
            rows.append(dict(**r,**e))
            print(r['split'],r['held'],e)
    save('verification.json',rows)
