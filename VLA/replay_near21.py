"""One decision per historical observation. Never connect to hardware."""
from boardless21 import *
from vla_v11_trial import Trial
from grasp_medicine import medicine_by_id
from collections import Counter
class Stop(Exception):pass
def forbidden(*args,**kwargs):raise AssertionError('hardware disabled')
if __name__=='__main__':
    results=[]
    for r,p in zip([r for r in read(DIR/'near_data.json') if r['split']=='test'],read(DIR/'worker.json'),strict=True):
        a=read(CAM/'vision_grasp_results'/r['episode'])
        s=read(a['source'])
        state=next(o for o in a['observations'] if o.get('visual',{}).get('image')==r['image'])['after']
        cfg=dict(vla_version='2.1',motion_profile=str(CAM/'grasp_motion_fixed_placement_trial.json'),arm_url='',vla_support_z_cm=read(DIR/'overview.json')['level']/10)
        t=Trial(cfg,DIR/'unused.json','抓取阿昔洛韦乳膏',preview=False,worker_factory=lambda cfg:None,reader=forbidden,sender=forbidden)
        t.scene=r['scene']
        t.save=lambda:None
        t.observe=lambda *args:(r,state)
        t.worker=type('Saved',(),{'query':lambda *args,**kw:p})()
        out=dict(image=r['image'],truth=r['phase'],phase=p['phase'])
        def stop(*args):
            out['decision']='plan' if len(args)==3 else 'closure_check_pass'
            raise Stop
        t.move=t.lift=stop
        candidates=[b for b in read(DIR/'boxes.json').get(s['image'],[]) if b['profile_id']==r['target']]
        t.first_label=(s['image'],candidates[0]['box'] if candidates else s['detection']['selected']['xyxy'])
        try:t.grasp(None,None,medicine_by_id(r['target']))
        except Stop:pass
        except ValueError as exc:out['decision']=str(exc)
        results.append(out)
    print(Counter((r['phase'],r['decision']) for r in results))
    save('near_controller.json',results)
