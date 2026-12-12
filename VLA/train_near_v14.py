"""Offline V1.4 near-distance regression. No camera, network or robot access."""
import os
import sys
from pathlib import Path
from collections import Counter
import numpy as np
import train_full_chain_v1 as v1

OUT = Path(__file__).with_name('V1.4_near_20261212')
ROOT = Path(os.environ.get('GRASP_VLA_ROOT', 'E:/medicine_vla'))


def collect():
    seen = set()
    for f in sorted(v1.REPORTS.glob('visual_approach_*.json'), reverse=True):
        d = v1.read(f)
        src = v1.local(d.get('source'))
        if not src:
            continue
        scene = v1.read(src)
        target = v1.target_of(scene)
        if target not in v1.TARGETS[:3]:
            continue
        day = f.name[16:24]
        split = 'test' if day >= '20261211' else 'validation' if day >= '20261207' else 'train'
        old = {Path(r['image']).name:r for r in d.get('vla_steps', [])}
        for i,o in enumerate(d['observations']):
            visual = o.get('visual')
            if not visual:
                continue
            image = v1.local(visual['image'])
            state = v1.joints(o)
            if not image or not state:
                continue
            digest = v1.fingerprint(image)
            if digest in seen:
                continue
            seen.add(digest)
            # Aim 5 mm below the top at box centre, independent of past offset choices.
            up = -np.array(scene['geometry']['table_down_normal_base'])
            up /= np.linalg.norm(up)
            delta = 10*(np.array(visual['top_center_base_cm'])-visual['tcp_base_cm']) - 5*up
            height = -10*visual['tcp_board_cm'][2]
            if not np.isfinite(delta).all() or not 0 < height < 120:
                continue
            step = old.get(image.name,{})
            yield dict(image=str(image), state=state, target=target, split=split,
                       file=f.name, index=i, digest=digest, completed=d['completed'],
                       delta=delta.tolist(), height=height, up=up.tolist(),
                       old=step.get('predicted_mm'), raw=step.get('raw_mode'))


def extract():
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ.setdefault('HF_HOME',str(ROOT/'hf-cache'))
    import train_first_frame_v12 as boxes
    rows=list(collect())
    print(Counter(r['split'] for r in rows),flush=True)
    OUT.mkdir(exist_ok=True)
    v1.write(OUT/'samples.json',rows)
    meta=v1.read(ROOT/'training/V1.1_first_frame_20261210_run2/evaluation.json')
    encoder=boxes.GridEncoder(Path(meta['base']),Path(meta['backbone']))
    x=[]
    for i in range(0,len(rows),8):
        x.extend(encoder.images([r['image'] for r in rows[i:i+8]]))
        if i%64==0:
            print(len(x),flush=True)
    cache=ROOT/'training'/OUT.name
    cache.mkdir(exist_ok=True)
    np.savez(cache/'features.npz', images=np.stack(x), digests=[r['digest'] for r in rows])


if __name__=='__main__':
    extract()

