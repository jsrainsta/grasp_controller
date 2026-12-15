from plan21 import *
from vla_text_grounding import Grounding
from grasp_medicine import motion_for_box
if __name__=='__main__':
    g=Grounding()
    t=Trial(dict(arm_url='',motion_profile=str(CAM/'grasp_motion_fixed_placement_trial.json'),vla_version='2.1'),DIR/'unused.json','请抓取红霉素软膏',preview=True,worker_factory=lambda config:None)
    rows=[]
    for r,output in zip([r for r in read(DIR/'near_data.json') if r['split']=='test'],read(DIR/'worker.json')):
        if output['phase']!='ready_for_closure_check': continue
        m=medicine_by_id(r['target'])
        xyz,pitch=t.pose(dict(zip('123456',r['state'])))
        region=motion_for_box(t.motion,{'geometry':{'assumed_box_dimensions_cm':m['dimensions_cm']}})['grasp_region']
        record=dict(image=r['image'],pitch=pitch,height=xyz[2]-read(DIR/'overview.json')['level']/10,limits=region['tcp_height_range_cm'])
        try:
            s=g.select(r['image'],'夹取'+m['name'])
            record['center']=(s['box'][0]+s['box'][2])/2
        except ValueError as e:record['error']=str(e)
        print(record,flush=True)
        rows.append(record)
    save('closure.json',rows)
