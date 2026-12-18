"""Opt-in V3.0 branch for one upright 38 x 64 mm demo bottle."""
from collections import Counter
import numpy as np

from bottle_grasp_policy import path_options, plan_hover, plan_to, tcp_board
from grasp_medicine import BOTTLE
from grasp_start_state import require_start_state
from run_bottle_trial import load_profile


def route_bottle(t):
    # Keep box requests, including misspellings, on the original language path.
    if any(k in t.instruction for k in ("盒", "膏")):
        return False
    score = t.worker.query("bottle_language", instruction=t.instruction)["score"]
    t.report["bottle_language_score"] = score
    if BOTTLE["name"] in t.instruction:
        return True
    if score <= 0:
        return False
    if not any(k in t.instruction for k in ("瓶", "奥美", "胶囊", "圆柱")):
        if t.worker.query("language", instruction=t.instruction)["profile_id"] is not None:
            return False
        raise ValueError("请明确药瓶名称，当前只支持直立奥美拉唑样瓶")
    return True


def correction(a, error, height, raw):
    delta = np.asarray(a["delta_mm"], float)
    if delta.shape != (3,) or not np.isfinite([*delta, *error, height, a["close_score"]]).all():
        raise ValueError("药瓶动作数据异常")
    aligned = max(abs(error)) <= 5
    if a["close_score"] >= .60 and aligned and 10 <= height <= 30:
        return None
    if not raw:
        delta[:2] /= max(1., np.linalg.norm(delta[:2])/10)
        delta[2] = np.clip(delta[2], -min(30, max(0, height-20)) if aligned else 0, 10)
    if height + delta[2] < 10 or np.linalg.norm(delta) < .2:
        raise ValueError("药瓶纠偏无法安全继续，请核对瓶轴和高度")
    return delta


def run_bottle(t, camera):
    profile = load_profile()
    t.report.update(bottle=True, target=BOTTLE, stage="identify")
    first, state = t.observe(camera, "identify")
    require_start_state(state["joint_median"], motion=t.motion)

    def position():
        return t.pose(state["joint_median"])[0]*10

    for attempt in range(2):
        a = t.worker.query("bottle_first", image=first["image"], state=first["state"],
                           tcp_mm=position().tolist(),instruction=t.instruction)
        first["bottle_prediction"] = a
        t.save()
        if a["view"] == "READY":
            break
        if attempt or a["view"] not in ("LOOK_UP", "LOOK_DOWN"):
            raise ValueError("未找到完整的直立药瓶")
        if t.reference_z is None:
            raise ValueError("补拍前需要台面参考高度")
        motion = [8., 0., 2.5] if a["view"] == "LOOK_UP" else [-3., 1.83, .5]
        # Observation starts behind the bottle. Only retreat or rise.
        _, pitch = t.pose(state["joint_median"])
        plane = np.diag([1., -1., -1., 1.])
        plane[2, 3] = t.reference_z + .7
        point = tcp_board(state["joint_median"], t.model, t.offset, plane)
        point[2] -= motion[2]
        direction = point[:2]/max(np.linalg.norm(point[:2]), 1e-6)
        options = []
        for retreat in ((0., 1., 2.) if motion[0]>0 else (1., 1.5, 2., 2.5, 3.)):
            goal = point.copy()
            goal[:2] -= direction*retreat
            for candidate in path_options(goal, state["joint_median"], t.model, t.offset,
                                          t.limits(state), plane, 0., Counter()):
                change = candidate["pitch_deg"]-pitch
                if 1 <= abs(change) <= 12 and change*motion[0] > 0:
                    options.append((abs(change-motion[0])+abs(retreat-motion[1]), candidate))
        if not options:
            raise ValueError("药瓶补拍无法安全达到目标俯仰方向")
        plan = min(options, key=lambda item: item[0])[1]
        t.report.update(status="observation_preview", observation_plan=plan)
        t.save()
        if t.preview:
            return t.report
        for segment in plan["segments"]:
            state = t.move(segment, state, "adjust_view")
        if a["view"] == "LOOK_UP":
            t.report["support_before_lookup_cm"] = t.reference_z
        first, state = t.observe(camera, "identify_again")

    t.scene = a["scene"]
    t.accept_height(first, state, t.scene["support_mm"]/10)
    top = np.asarray(t.scene["top"])
    hover = np.asarray(a["hover_mm"])
    if not np.isfinite([*top, *hover]).all() or np.linalg.norm(hover[:2]-top[:2]) > 5:
        raise ValueError("药瓶悬停点与瓶盖中心不一致")
    board = np.diag([1., -1., -1., 1.])
    board[2, 3] = t.support
    axis = hover[:2]*[.1, -.1]
    preferred = round(hover[2]/10-t.support, 2)
    pitch31=None
    if t.version in ("3.1","3.2","3.3"):
        pitch31=float(a["pitch_deg"])
        if not np.isfinite(pitch31) or not 7 <= preferred <= 15:
            raise ValueError("模型悬停高度或角度无效")
        t.report.update(action31=a["action31"],hover_xyz_mm_pitch_deg=[*hover.tolist(),pitch31])
        if t.version in ("3.2","3.3"):
            t.report["action32"]=a["action32"]
        print(f"V{t.version} 模型悬停 XYZ(mm)、俯仰角(度)",np.round([*hover,pitch31],2).tolist(),flush=True)
    if 7 <= preferred <= 15 and preferred != profile["hover_heights_cm"][0]:
        profile["hover_heights_cm"].insert(0, preferred)
    t.report["stage"] = "hover"
    plan = plan_hover(axis, state["joint_median"], t.model, t.offset, t.limits(state), board, profile, preferred_pitch=pitch31)
    if pitch31 is not None:
        t.report.update(hover_execution_xyz_cm=[float(axis[0]),float(-axis[1]),float(plan["hover_height_cm"]+t.support)],
                        planned_pitch_deg=plan["approach_paths"][-1]["pitch_deg"])
    t.report.update(hover_plan=plan, hover_waypoints=[s for path in plan["approach_paths"]
                                                    for s in path["segments"]])
    if t.preview:
        t.report.update(status="hover_preview")
        t.save()
        return t.report

    def current():
        return tcp_board(state["joint_median"], t.model, t.offset, board)

    def go(point, floor, purpose):
        nonlocal state
        path = plan_to(point, state["joint_median"], t.model, t.offset, t.limits(state), board, floor,
                       preferred_pitch=pitch31 if purpose=="hover" else None)
        if pitch31 is not None and purpose=="hover":
            t.report["planned_pitch_deg"]=float(path["pitch_deg"])
            print("药瓶规划采用 XYZ(mm)、俯仰角(度)",np.round([*(np.array(t.report["hover_execution_xyz_cm"])*10),path["pitch_deg"]],2).tolist(),flush=True)
        for segment in path["segments"]:
            state = t.move(segment, state, purpose)

    state = t.move({"1": profile["open_target"]}, state, "open")
    h = plan["hover_height_cm"]
    go([*current()[:2], -h], 0., "raise")
    go([*axis, -h], profile["height_cm"], "hover")
    if pitch31 is not None:
        t.log_hover_readback(state)
    previous, last, context = [0.]*3, None, None
    for i in range(profile["maximum_corrections"]+1):
        frame, state = t.observe(camera, "near")
        pos = position()
        error = top[:2]-pos[:2]
        height = float(pos[2]-10*t.support)
        actual = (pos-last).tolist() if last is not None else [0.]*3
        answer = t.worker.query("bottle_near", image=frame["image"], height=height,
                                error=error.tolist(), previous=previous, actual=actual, context=context)
        frame.update(bottle_action=answer, actual_mm=actual, xy_to_axis_mm=error.tolist(),
                     height_mm=height, z_error_mm=height-20)
        t.save()
        print(f"药瓶近图 {i} 距台面 {height:.1f} mm，XY 到瓶轴 {error.round(1)} mm，"
              f"Z 高出目标 {height-20:+.1f} mm，建议 {answer['delta_mm']}，闭爪分数 {answer['close_score']:.3f}", flush=True)
        delta = correction(answer, error, height, t.raw)
        if delta is None:
            break
        if i == profile["maximum_corrections"]:
            raise ValueError("药瓶纠偏次数耗尽")
        frame["requested_mm"] = delta.tolist()
        last, previous, context = pos, answer["delta_mm"], answer["context"]
        go(current()+delta*[.1, -.1, -.1], 1., "near_correction")

    goal = t.config.get("strength", profile["close_target"])
    t.report.update(stage="close", jaw_target=goal)
    tol = profile["close_position_tolerance"]
    state = t.move({"1": goal}, state, "close", tolerance=tol)
    samples = [next(v["position"] for v in s["data"]["joint_positions"] if v["id"] == 1)
               for s in state["pose_samples"]]
    t.report.update(jaw_samples=samples)
    print("药瓶闭爪目标", goal, "回读", samples, flush=True)
    if len(samples) < 5 or max(samples)-min(samples) > profile["close_stability_tolerance"] or any(
            abs(x-goal) > tol for x in samples):
        raise ValueError("药瓶闭爪回读不稳定，停止试提")
    t.report.update(closure_confirmed=True, stage="lift")
    go(current()+[0., 0., -profile["lift_cm"]], 0., "lift")
    t.report.update(status="vla24_lifted", trial_lift_completed=True, travel_allowed=False)
    t.save()
    return t.report
