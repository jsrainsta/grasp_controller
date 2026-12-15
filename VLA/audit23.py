from pathlib import Path
import json,sys
import numpy as np
B=Path(__file__).with_name('V2.3_20261215')
def read(name):return json.loads((B/(name+'.json')).read_text(encoding='utf8'))
def audit():
    import struct
    raw=Path('E:/medicine_vla/training/V2.3_20261215/close.safetensors').read_bytes()
    n=struct.unpack('<Q',raw[:8])[0]
    meta=json.loads(raw[8:8+n])
    def weight(k):
        w=meta[k]
        return np.frombuffer(raw,dtype='<f4',offset=n+8+w['data_offsets'][0],count=int(np.prod(w['shape']))).reshape(w['shape'])
    def predict(x):
        for i in (0,2,4):
            x=x@weight(str(i)+'.weight').T+weight(str(i)+'.bias')
            if i!=4:x=x/(1+np.exp(-x))
        return 1/(1+np.exp(-x[:,0]))>=read('closure')['threshold']
    for split in ['live','test']:
        rows=[r for r in read('closure_rows') if r['split']==split]
        y=np.array([bool(r['close']) for r in rows])
        h=np.array([r['h'] for r in rows]);z=np.array([r['z'] for r in rows])
        a=np.array([r['features'] for r in rows])
        def pred(a,h):return predict(np.column_stack((a,h/20,(z-20)/2,(h-z)/5)))
        base=pred(a,h)
        assert np.array_equal(base,[r['probability']>=.8 for r in rows])
        for label,v in [('full',base),('height_only',(h>=10)&(h<=z+2.5)),('shuffle_expert',pred(np.roll(a,7,0),h)),('shuffle_height',pred(a,np.roll(h,7)))]:
            print(split,label,'TP FP changes',sum(y&v),sum(~y&v),sum(v!=base))
        print('all permutations',np.mean([np.mean(pred(np.roll(a,i,0),h)!=base) for i in range(1,len(h))]))
def check():
    sys.path.insert(0,str(B.parents[1]/'k210_camera'))
    from vla_label21 import consistent,label_match
    files=sorted((B.parents[1]/'k210_camera/vision_grasp_images/20261215').glob('*.jpg'))
    ps=read('proposals')
    for r in read('closure_rows'):
        if r['split']!='live' or r['probability']<.8:continue
        path=str(files[r['episode']])
        for p in ps[path]:
            a=label_match(path,p['box'],r['image'],check_print=True)
            assert not a or 'color_agreement' not in a
            print(r['episode'],p['profile_id']==r['target'],consistent(a,allow_print=True))
audit()
check()
