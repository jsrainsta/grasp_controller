"""Explicit bottle tolerances and broad nominal path search. No device access."""
import collections
import math
import numpy as np
from bottle_geometry import BottleError
from fit_grasp_handeye import robot_frame
from plan_fixed_box_grasp import ik


def tcp_board(joints, model, offset, T_base_board):
    T = robot_frame(joints, model, 'pitch_tool')
    point = T[:3, :3] @ offset + T[:3, 3]
    return (np.linalg.inv(T_base_board) @ np.r_[point, 1])[:3]


def approach_decision(tcp, axis_xy, profile):
    tcp, axis_xy = np.asarray(tcp, float), np.asarray(axis_xy, float)
    error = axis_xy-tcp[:2]
    height = -float(tcp[2])
    aligned = bool(np.all(abs(error) <= profile['xy_tolerance_cm']))
    low, high = profile['grasp_height_range_cm']
    if aligned and low <= height <= high:
        return dict(ready=True, delta_board_cm=[0., 0., 0.], height_cm=height, error_xy_cm=error.tolist())
    horizontal = error.copy()
    norm = np.linalg.norm(horizontal)
    if norm > profile['near_xy_step_cm']:
        horizontal *= profile['near_xy_step_cm']/norm
    # In the allowed height band, only align: do not insist on 20 mm or re-lift.
    delta_z = 0.
    descent_phase='none'
    if height > high:
        far_height=profile.get('far_descent_height_cm',4.)
        if height>far_height:
            step=min(profile.get('far_descent_step_cm',3.),height-far_height)
            descent_phase='far_descent'
        elif height-high<=profile['fine_descent_cm']+1e-9:
            step=profile['fine_descent_cm']
            descent_phase='final_descent'
        else:
            step=profile['descent_step_cm']
            descent_phase='near_descent'
        delta_z = min(step, height-profile['grasp_height_target_cm']) if aligned else 0.
    elif height < low:
        delta_z = height-profile['grasp_height_target_cm']
    return dict(ready=False, delta_board_cm=[*horizontal.tolist(), delta_z], height_cm=height,
                error_xy_cm=error.tolist(), descent_phase=descent_phase,
                phase='align_and_descend' if delta_z>=0 else 'raise_from_below_grasp_band')


def angle_candidates(current_pitch):
    # Full pitch domain; real joint limits/IK decide, no bottle tilt veto.
    angles = [current_pitch, -80., -90., -70., -60., -55., -45., -30., 0.]
    angles.extend(range(-180, 181, 5))
    return list(dict.fromkeys(round(float(x), 3) for x in angles))


def pose_candidates(point_board, joints, model, offset, limits, T_base_board, stats):
    point = (T_base_board @ np.r_[point_board, 1])[:3]
    current_pitch = model.forward({int(k):v for k,v in joints.items()})['pitch_deg']
    found = []
    for pitch in angle_candidates(current_pitch):
        yaw = math.atan2(point[1], point[0]); theta = math.radians(pitch)
        for _ in range(8):
            c,s,ct,st = math.cos(yaw),math.sin(yaw),math.cos(theta),math.sin(theta)
            R = np.array([[c*ct,-s,-c*st],[s*ct,c,-s*st],[st,0,ct]])
            tool = point-R@offset
            yaw = math.atan2(tool[1], tool[0])
        solutions = ik(tool, pitch, model.to_config())
        if not solutions: stats['ik_no_solution'] += 1
        for solution in solutions:
            target = solution['illustrative_joint_positions_not_for_execution']
            if any(not limits[int(k)][0] <= v <= limits[int(k)][1] for k,v in target.items()):
                stats['joint_limit'] += 1; continue
            end = {**joints, **target}
            actual = tcp_board(end, model, offset, T_base_board)
            error = float(np.linalg.norm(actual-point_board))
            # A 1 mm numerical IK reconstruction tolerance, not physical accuracy.
            if error > .1:
                stats['ik_reconstruction'] += 1; continue
            cost = .01*sum(abs(target[k]-joints[k]) for k in target) + .02*abs(pitch+80)
            found.append((cost, end, pitch, error))
    return sorted(found, key=lambda p:p[0])


def transition(start, end, model, offset, board, floor):
    largest = max(abs(end[k]-start[k]) for k in ('3','4','5','6'))
    samples = max(2, int(largest)+1)
    minimum = float('inf')
    for f in np.linspace(0, 1, samples):
        j = {**start, **{k:round(start[k]+f*(end[k]-start[k])) for k in ('3','4','5','6')}}
        minimum = min(minimum, -tcp_board(j, model, offset, board)[2])
    if minimum < floor:
        return None
    # Small joint moves are execution segments, not claims about linear TCP paths.
    count = max(1, math.ceil(largest/60))
    segments = [{k:round(start[k]+f*(end[k]-start[k])) for k in ('3','4','5','6')}
                for f in np.linspace(0,1,count+1)[1:]]
    return dict(segments=segments, minimum_tcp_height_cm=minimum)


def path_options(point, joints, model, offset, limits, board, floor, stats, maximum=None, preferred_pitch=None):
    paths=[];seen=set()
    candidates=pose_candidates(np.asarray(point), joints, model, offset, limits, board, stats)
    if preferred_pitch is not None:
        candidates.sort(key=lambda c:c[0]+abs(c[2]-preferred_pitch))
    for cost, end, pitch, error in candidates:
        key=tuple(end[k] for k in ('3','4','5','6'))
        if key in seen:continue
        seen.add(key)
        path=transition(joints,end,model,offset,board,floor)
        if path is None:stats['path_below_floor']+=1;continue
        paths.append(dict(**path,end_joints=end,pitch_deg=pitch,ik_error_cm=error,cost=cost))
        if maximum is not None and len(paths)>=maximum:break
    return paths


def plan_to(point, joints, model, offset, limits, board, floor, stats=None, *, preferred_pitch=None):
    stats = collections.Counter() if stats is None else stats
    paths=path_options(point,joints,model,offset,limits,board,floor,stats,maximum=1,preferred_pitch=preferred_pitch)
    if paths:return paths[0]
    raise BottleError('路径规划', 'no_pose_path', '该目标没有通过关节限位及支撑面路径检查的候选',
                      target_board_cm=list(map(float,point)), floor_cm=float(floor), rejected=dict(stats))


def plan_hover(axis_xy, joints, model, offset, limits, board, profile, *, preferred_pitch=None):
    start = tcp_board(joints, model, offset, board)
    stats = collections.Counter(); failures = []
    for height in profile['hover_heights_cm']:
        waypoints = [[start[0],start[1],-height], [*axis_xy,-height]]
        beams=[(0.,[],dict(joints))]
        try:
            for index, point in enumerate(waypoints):
                floor = min(-start[2], 0.) if index == 0 else profile['height_cm']
                expanded=[]
                for cost,paths,state in beams:
                    options=path_options(point,state,model,offset,limits,board,floor,stats,maximum=8,preferred_pitch=preferred_pitch if index else None)
                    for path in options:
                        penalty=abs(path['pitch_deg']-preferred_pitch) if index and preferred_pitch is not None else 0.
                        expanded.append((cost+path['cost']+penalty,paths+[path],path['end_joints']))
                beams=sorted(expanded,key=lambda b:b[0])[:8]
                if not beams:raise BottleError('路径规划','hover_leg_unreachable','当前悬停高度的升高或横移没有可用路径',leg=index)
            # Complete nominal descent/lift feasibility for this hover, including band alternatives.
            for _,paths,state in beams:
                for grasp_height in profile['grasp_height_candidates_cm']:
                    grasps=path_options([*axis_xy,-grasp_height],state,model,offset,limits,board,0.,stats,maximum=8)
                    for grasp in grasps:
                        try:
                            lift=plan_to([*axis_xy,-(grasp_height+profile['lift_cm'])],grasp['end_joints'],
                                         model,offset,limits,board,0.,stats)
                            return dict(hover_height_cm=height, approach_paths=paths, grasp_preview=grasp,
                                        lift_preview=lift, grasp_height_cm=grasp_height, rejected=dict(stats),
                                        search_beam_width=8,
                                        collision_model='nominal TCP vs support only; jaw/bottle/nearby obstacles not modelled')
                        except BottleError:continue
            raise BottleError('路径规划','descent_or_lift_unreachable','悬停可达，但抓高候选及提取没有完整路径')
        except BottleError as exc:
            failures.append(dict(height_cm=height, failure=exc.as_dict()))
    raise BottleError('预接近规划','hover_exhausted','已遍历宽幅悬停高度和俯仰候选，仍无完整接近—抓取—提取路径',
                      heights_cm=profile['hover_heights_cm'], rejected=dict(stats), attempts=failures)
