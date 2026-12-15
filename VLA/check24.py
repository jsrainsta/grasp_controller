import sys,json
from pathlib import Path
D=Path(__file__).with_name('V2.4_20261215')
C=D.parents[1]/'k210_camera'
sys.path.insert(0,str(C))
from vla_v11_trial import Trial
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
if __name__=='__main__':
    trial=Trial(dict(arm_url='',vla_version='2.4',motion_profile=str(C/'grasp_motion_fixed_placement_trial.json')),D/'unused.json','夹取阿昔洛韦乳膏',preview=True,worker_factory=lambda cfg:None)
    results=[]
    report=read(D/'active.json')
    for r in report['rows']:
        if r['kind']!='before':continue
        a=read(C/'controller_results'/(r['run']+'.json'))['observation_retract']
        state=read(a['source_observation'])['after']
        state['joint_median']=a['start_joints']
        trial.support=float(trial.pose(a['start_joints'])[0][2])-a['starting_clearance_cm']-2.5
        action=['READY','LOOK_UP','LOOK_DOWN','NOT_FOUND'][r['label']]
        try:
            plan=trial.observation_path(state,dict(motion=report['motions'][action]))
            res=plan['scale']
        except ValueError as e:res=str(e)
        results.append(dict(pair=r['pair'],split=r['split'],direction=action,scale=res))
    print([r['scale'] for r in results])
    (D/'plans.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
