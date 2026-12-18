from pairs33 import *
import tempfile
def variant(arg):
    i,gain=arg
    im,f=idx[i]
    q=read(D.parents[1]/'k210_camera/controller_results'/f)['observations'][0]['state']
    a=V['after'][i]
    with tempfile.TemporaryDirectory() as tmp:
        p=str(Path(tmp)/'sample.png')
        cv2.imwrite(p,cv2.convertScaleAbs(cv2.imread(im),alpha=gain))
        return dict(i=i,gain=gain,sc={str(c):measure(p,q,b,keys[c]) for c,b in enumerate(a['boxes']) if a['scores'][c]>.4})
if __name__=='__main__':
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:
        data=list(pool.map(variant,[(r['i'],g) for r in read(D/'pairs.json') if r['ref'] and len(r['sc'])==2 for g in (.72,1.18)]))
    (D/'lighting.json').write_text(json.dumps(data))
