"""Match the selected package print across scale changes and partial views."""
import cv2
import numpy as np

def consistent(match, *, allow_print=False):
    return print_supported(match,allow_print=allow_print) and abs(match['center'][0]-320)<=35

def print_supported(match, *, allow_print=False):
    if not match:
        return False
    return bool((allow_print or match['color_agreement']>=.75) and match['count']>=8 and match['fraction']>=.35
                and 1.3<=match['scale']<=2.5 and min(match['span'])>=15
                and max(match['span'])>=70)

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
        geometry["print_x"]=np.percentile(pts[:,0],[0,50,100]).tolist()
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


def near_edges(path, match):
    """Find a pair of long sides around the tracked print in a K210 near frame."""
    gray=cv2.imdecode(np.fromfile(path,np.uint8),0)
    if gray is None or gray.shape!=(480,640):
        return None
    lines=cv2.HoughLinesP(cv2.Canny(gray,25,75),1,np.pi/180,45,minLineLength=95,maxLineGap=20)
    if lines is None:
        return None
    low,mid,high=match["print_x"]
    sides=[]
    for x,y,u,v in lines.reshape(-1,4).astype(float):
        if abs(v-y)<95 or abs(x-u)>.10*abs(v-y) or max(y,v)<310:
            continue
        slope=(u-x)/(v-y)
        sides.append((x+(360-y)*slope,slope,abs(y-v)))
    pairs=[]
    for left,a,h in sides:
        for right,b,k in sides:
            if (155<left<320<right<485 and 90<=right-left<=260 and abs(a-b)<.1
                    and left<=low+8 and right>=high-8 and left<mid<right):
                pairs.append((h+k,left,right))
    if not pairs:
        return None
    _,left,right=max(pairs)
    return dict(left=float(left),right=float(right),center=float((left+right)/2))


def tracked_center(frames):
    """Only reconsider the projected center when the same print remained visible."""
    if len(frames)<2:
        return None
    matches=[f.get("print_match") for f in frames]
    if any(not m or not print_supported(m,allow_print=True) for m in matches):
        return None
    if any(abs(a["print_x"][1]-b["print_x"][1])>35 for a,b in zip(matches,matches[1:])):
        return None
    edges=[near_edges(f["image"],f["print_match"]) for f in frames[-2:]]
    if any(not e or abs(e["center"]-320)>35 for e in edges):
        return None
    if abs(edges[0]["center"]-edges[1]["center"])>20:
        return None
    return edges


def visible_sides31(frames, *, tilted=False):
    """Check the last two near views when perspective skews the first-frame projection."""
    if len(frames)<2:
        return None
    prev,now=[f.get("print_match") for f in frames[-2:]]
    if not print_supported(now,allow_print=True) or not prev:
        return None
    # The median can move when different letters come into focus. Check both
    # ends of the matched print as well, before independently fitting the sides.
    stable_span=tilted and all(abs(prev["print_x"][i]-now["print_x"][i])<=12 for i in (0,2))
    if (prev["count"]<12 or prev["fraction"]<.35 or min(prev["span"])<15
            or max(prev["span"])<60 or not 1.3<=prev["scale"]<=2.5
            or (abs(prev["print_x"][1]-now["print_x"][1])>35 and not stable_span)
            or abs(prev["center"][0]-now["center"][0])>20):
        return None
    edges=[]
    for frame in frames[-2:]:
        gray=cv2.imdecode(np.fromfile(frame["image"],np.uint8),0)
        if gray is None or gray.shape!=(480,640):
            return None
        lines=cv2.createLineSegmentDetector().detect(gray)[0]
        if lines is None:
            return None
        low,_,high=frame["print_match"]["print_x"]
        sides=[]
        for x,y,u,v in lines.reshape(-1,4).astype(float):
            if abs(v-y)<80 or not min(y,v)<=360<=max(y,v):
                continue
            slope=(u-x)/(v-y)
            if abs(slope)<=.14:
                sides.append((x+(360-y)*slope,slope,abs(v-y)))
        pairs=[(h+k,left,right) for left,a,h in sides for right,b,k in sides
               if 155<left<min(low,320) and max(high,320)<right<485
               and 90<=right-left<=260 and abs(a-b)<.15]
        if not pairs and tilted:
            # Faint oblique sides can be broken into fragments by the printed label.
            lines=cv2.HoughLinesP(cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),10,30),
                                  1,np.pi/360,35,minLineLength=78,maxLineGap=26)
            if lines is None:
                return None
            sides=[]
            for x,y,u,v in lines.reshape(-1,4).astype(float):
                if abs(y-v)<80 or min(y,v)>360 or max(y,v)<320:
                    continue
                slope=(u-x)/(v-y)
                if abs(slope)<=.30:
                    sides.append((x+(360-y)*slope,slope,abs(v-y)))
            pairs=[(h+k,left,right) for left,a,h in sides for right,b,k in sides
                   if 155<left<min(low,320) and max(high,320)<right<485
                   and 130<=right-left<=240 and abs(a-b)<.13 and a*b>0
                   and max(h,k)>=150]
        if not pairs:
            return None
        _,left,right=max(pairs)
        center=float((left+right)/2)
        if abs(center-320)>35 or any(abs((l+r)/2-center)>20 for _,l,r in pairs):
            return None
        edges.append(dict(left=float(left),right=float(right),center=center,method="near_segments"))
    return edges if abs(edges[0]["center"]-edges[1]["center"])<=20 else None
