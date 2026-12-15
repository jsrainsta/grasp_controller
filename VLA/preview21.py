"""Replay saved images through actual OCR and controller, with no hardware."""
from plan21 import *
from vla_text_grounding import Grounding
from unittest.mock import patch
from collections import Counter
class Saved:
    def query(self,stage,**kw):
        if stage=='propose':return dict(boxes=boxes[kw['image']])
        assert stage=='hover'
        scene=search(kw['image'],kw['state'],kw['box'],kw['target'],level)
        return dict(scene=scene,goal=[*hover_goal(scene['top']),-65.])
def offline(*args,**kw):raise AssertionError('hardware disabled')
if __name__=='__main__':
    boxes=read(DIR/'boxes.json')
    level=read(DIR/'overview.json')['level']
    data=read(DIR.parent/'V1.3_hover_20261211/evaluation.json')
    sources={r['image']:r for k in ('train','validation','test','live_replay') for r in (data[k] if k=='train' else data[k]['rows'])}
    g=Grounding()
    results=[]
    for r in read(DIR/'spread.json'):
        if r['split']!='test':continue
        src=read(sources[r['image']]['source'])
        state=read(src.get('registered_scene') or src['source'])['before']
        cfg=dict(arm_url='',vla_version='2.1',vla_support_z_cm=level/10,motion_profile=str(CAM/'grasp_motion_fixed_placement_trial.json'),
                 fallback_motion_profile=str(CAM/'grasp_motion_far_placement_trial.json'))
        trial=Trial(cfg,DIR/'unused.json','请抓取'+medicine_by_id(r['target'])['name'],preview=True,worker_factory=lambda config:Saved(),reader=offline,sender=offline)
        trial.save=lambda:None
        trial.register_board=offline
        trial.observe=lambda *args:(r,state)
        with patch('vla_v11_trial.Grounding',return_value=g):
            try:trial.run(None)
            except ValueError as exc:trial.report['error']=str(exc)
        results.append(dict(image=r['image'],expected=r['target'],**trial.report))
        print(len(results),trial.report.get('error',trial.report['status']),flush=True)
    save('previews.json',results)
    print(Counter(r['status'] for r in results))
