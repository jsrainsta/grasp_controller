"""Offline only: run the controller's height decision and path planner on saved poses."""
from boardless21 import CAM, DIR, read, json, np
from search21 import hover_goal, medicine_by_id
from vla_v11_trial import Trial

def main():
    states = {}
    for file in (CAM/'controller_results').glob('*pipeline.json'):
        for o in read(file).get('observations', []):
            if o.get('stage','').startswith('identify'):
                states[o['image']] = o
    results = []
    for row in read(DIR.parent/'support_replay.json'):
        if row['group']!='manual':
            continue
        frame = states[row['image']]
        state = frame['after']
        cfg = dict(arm_url='', vla_version='2.41', vla_support_z_cm=row['reference']/10,
                   motion_profile=str(CAM/'grasp_motion_fixed_placement_trial.json'),
                   fallback_motion_profile=str(CAM/'grasp_motion_far_placement_trial.json'))
        trial = Trial(cfg,DIR/'unused.json','抓取'+medicine_by_id(row['target'])['name'],preview=True,worker_factory=lambda _:None)
        trial.save = lambda:None
        trial.scene = row
        trial.box_top = np.array(row['top'])/10
        target = medicine_by_id(row['target'])
        try:
            if row['cost']>1.5:
                raise ValueError('盒边不可靠')
            trial.accept_height(frame,state,float(trial.box_top[2]-target['dimensions_cm'][2]))
            trial.hover_paths(np.r_[hover_goal(row['top']),-65.],state,target)
            result='ok'
        except ValueError as error:
            result=str(error)
        results.append(dict(image=row['image'],reference=row['reference'],result=result))
    (DIR.parent/'support_paths.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    print('planned',sum(r['result']=='ok' for r in results),len(results))

if __name__=='__main__':
    main()
