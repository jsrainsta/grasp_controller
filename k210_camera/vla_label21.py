"""Match the selected package print across scale changes and partial views."""
import cv2
import numpy as np

def consistent(match, *, allow_print=False):
    if not match:
        return False
    return bool((allow_print or match['color_agreement']>=.75) and match['count']>=8 and match['fraction']>=.35
                and 1.3<=match['scale']<=2.5 and min(match['span'])>=15
                and max(match['span'])>=70 and abs(match['center'][0]-320)<=35)

def label_match(first, box, near, *, check_print=False):
    images = [cv2.imdecode(np.fromfile(p,np.uint8),1) for p in (first,near)]
    sift = cv2.SIFT_create(contrastThreshold=.02)
    (a,d),(b,e) = [sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),None) for im in images]
    if d is None or e is None or len(e)<2:
        return None
    x,y,u,v = box
    pairs = {}
    for m,n in cv2.BFMatcher().knnMatch(d,e,k=2):
        i,j = a[m.queryIdx].pt
        h,k = b[m.trainIdx].pt
        if (m.distance < .78*n.distance and x+6<i<u-6 and y+6<j<v-6
                and 185<h<455 and k<440):
            pairs[(round(h),round(k))] = ((i,j),(h,k))
    if len(pairs)<6:
        return None
    src,dst = np.array(list(pairs.values()),np.float32).transpose(1,0,2).copy()
    mat,mask = cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=4)
    if mat is None:
        return None
    pts = dst[mask.ravel()>0]
    geometry=dict(count=len(pts),fraction=float(mask.mean()),center=(mat@[(x+u)/2,(y+v)/2,1]).tolist(),
                  scale=float(np.linalg.norm(mat[:,0])),span=np.ptp(pts,axis=0).tolist())
    if check_print:
        return geometry
    # Compare the ink within the projected package, ignoring neutral background.
    def ink(im):
        return im.astype(np.float32)-im.mean(axis=2,keepdims=True)
    roi=np.zeros(images[0].shape[:2],np.uint8)
    roi[max(0,int(y)+6):int(v)-6,max(0,int(x)+6):int(u)-6]=1
    ref=cv2.warpAffine(ink(images[0])*roi[:,:,None],mat,images[1].shape[1::-1])
    now=ink(images[1])
    colored=np.linalg.norm(ref,axis=2)>45
    agreement=(ref*now).sum(axis=2)>.7*np.linalg.norm(ref,axis=2)*np.maximum(25,np.linalg.norm(now,axis=2))
    color=float(agreement[colored].mean()) if colored.sum()>1000 else 0.
    return dict(**geometry,color_agreement=color)
