"""One-step planning only, at actual archived poses. No devices."""
from train_near_v14 import OUT, v1
from guarded_visual_approach import bounded_vla_delta, choose_step, nominal_model, pitch_in_profile
from grasp_motion_profile import load_motion_profile
from grasp_medicine import motion_for_box
from grasp_approach_policy import approach_decision
from near_v14 import prior, movement
from collections import Counter
import numpy as np


def check(r):
    d=v1.read(v1.REPORTS/r['file'])
    scene=v1.read(v1.local(d['source']))
    motion=motion_for_box(load_motion_profile(d['motion_profile']),scene)
    o=d['observations'][r['index']]
    v=o['visual']
    state=o.get('reuse_validation_read') or o['after']
    q=state['joint_median']
    actual=[q[str(j)] for j in range(1,7)]
    if actual!=r['state']:
        # Reuse the identical image embedding with the more recent state.
        from near_v14 import extra
        with np.load(OUT/'near.npz') as w:
            change=prior(actual,r['top'],r['up'])-prior(r['state'],r['top'],r['up'])
            diff=extra(actual,r['target'])-extra(r['state'],r['target'])
            change+=diff@w['coef'][-len(diff):]
            r['new']=movement(r['pred']+change,w['gain']).tolist()
    model=nominal_model()
    pitch=model.forward({int(k):j for k,j in q.items()})['pitch_deg']
    limits={l['id']:(l['min'],l['max']) for l in state['status']['data']['servo_limits']}
    h=r['height']/10
    up=np.array(r['up'])
    dec=approach_decision(v['tcp_board_cm'],v['T_board_object'],motion)
    ret=dict(file=r['file'],i=r['index'],phase=dec['phase'])
    floor=motion['minimum_nominal_pad_height_cm']
    offset=v1.read(v1.local(d['tcp_profile']))['offset_tool_cm']
    kwargs={}
    step=next(j for j,v in enumerate(d['vla_steps']) if v1.local(v['image'])==v1.local(r['image']))
    if step:
        last=d['commands'][step-1]
        if last['endpoint']=='move' and last.get('start_joint_positions'):
            targets={str(t['id']):t['position'] for t in last['request']['targets']}
            bias={j:q[j]-v for j,v in targets.items()}
            if max(map(abs,bias.values()))<=10:
                kwargs=dict(joint_bias=bias,previous_joint_delta={j:v-last['start_joint_positions'][j] for j,v in targets.items()})
    for key in ('old','new'):
        delta,horizontal=bounded_vla_delta(r[key],up,h,motion,dec,pitch_in_profile(pitch,motion),
                                         distance_head=key=='new')
        if h<=3.5 and motion.get('adaptive_pitch_search'):
            delta+=up*max(0.,-(.30 if h<=2.8 else .5)-delta@up)
        minimum=max(floor,h-.05) if horizontal else floor
        ret[key+'_delta']=(delta*10).tolist()
        try:
            plan=choose_step(model,q,delta,offset,limits,h,up,minimum,motion['preferred_nominal_pitch_deg'],
                             motion['nominal_pitch_range_deg'],horizontal_only=horizontal,
                             fine_horizontal_search=key=='new',**kwargs)
            ret[key]=plan['requested_step_scale']
        except ValueError:
            ret[key]=0
    return ret


if __name__=='__main__':
    rows=v1.read(OUT/'evaluation.json')['replay']
    plans=[check(r) for r in rows if r['old']]
    for k in ('old','new'):
        print(k,Counter(p[k] for p in plans))
    print(Counter(p['phase'] for p in plans))
    v1.write(OUT/'plans.json',plans)
