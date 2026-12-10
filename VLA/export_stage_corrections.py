"""Build a near-camera dataset with separate stage, position and XYZ answers."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from annotate_near_images import CAMERA, CONTEXT, INTRINSICS, RUNS, encode_centerline, geometry
from export_demos import ROOT, TASKS, action_windows, basename, closure_passed, read_json

sys.path.insert(0, str(CAMERA))
from grasp_approach_policy import approach_decision
from grasp_medicine import motion_for_box, observation_target
from grasp_motion_profile import load_motion_profile, pitch_in_profile
from sample_grasp_handeye import nominal_model

STAGE_EXPLANATIONS = {
    "align_horizontally": "The gripper is laterally outside the approach band. Align in the table plane while keeping height.",
    "descend_small_step": "The lateral alignment permits descent. Lower the gripper a small amount and observe again.",
    "ready_for_closure_check": "The estimated pose is inside the contact region. Finish correction and request a separate closure check.",
    "observation_unreliable": "The box or reference board could not be localized reliably. Hold position and obtain a new observation.",
    "review_pose": "The gripper pitch is outside the accepted range. Review the pose before moving.",
    "review_motion": "This observation needs motion review before it can be used as an action example.",
}


def make_label(visual, joints, motion, rotation, offset, model):
    tcp = np.asarray(visual["tcp_board_cm"])
    obj = np.asarray(visual["T_board_object"])
    decision = approach_decision(tcp, obj, motion, grasp_offset_board=offset)
    pitch = model.forward({int(key): value for key, value in joints.items()})["pitch_deg"]
    if not pitch_in_profile(pitch, motion):
        return "review_pose", None, decision
    if decision["ready"]:
        return "ready_for_closure_check", None, decision
    phase = decision["phase"]
    delta = np.array(decision["delta_board_cm"]) * 10
    if phase.startswith("raise_") or (abs(delta[2]) < 1e-6 and np.linalg.norm(delta[:2]) < .1):
        return "review_motion", None, decision
    if phase.startswith("horizontal_"):
        delta[2] = 0
        norm = np.linalg.norm(delta[:2])
        if norm < .1:
            return "review_motion", None, decision
        delta *= min(1., 6 / norm)
        stage = "align_horizontally"
    elif delta[2] > 0:
        remaining = max(0., -tcp[2] - motion["grasp_region"]["tcp_height_target_cm"]) * 10
        if remaining < .5:
            return "review_motion", None, decision
        # Leave a second observation when appreciably above the target.
        down = min(delta[2], 3 if -tcp[2] <= 2.8 else 5,
                   remaining / 2 if remaining > 4 else remaining)
        delta[:] = [0, 0, down]
        stage = "descend_small_step"
    else:
        return "review_motion", None, decision
    return stage, (rotation @ delta).tolist(), decision


def scene_parameters(log):
    source = read_json(Path(log["source"]))
    motion = motion_for_box(load_motion_profile(Path(log["motion_profile"]) if log["motion_profile"] else None), source)
    rotation = np.asarray(read_json(Path(source["calibration"]))["candidates"][0]["T_base_board_cm"])[:3, :3]
    return source, motion, rotation, log.get("grasp_offset_board_cm")


def main():
    reports = CAMERA / "vision_grasp_results"
    photos = {}
    for image in (CAMERA / "vision_grasp_images").rglob("*.jpg"):
        photos[image.name] = None if image.name in photos else image
    closures = {basename(d.get("source")): d for p in reports.glob("grasp_trial_20261209*.json")
                if (d := read_json(p))}
    intrinsics = read_json(INTRINSICS)
    matrix = np.asarray(intrinsics["camera_matrix_px"])
    distortion = np.asarray(intrinsics["distortion_coefficients"])
    model = nominal_model()
    rows, audit, episodes, misses = [], [], [], Counter()
    old_path = RUNS / "smolvla_annotated_near_images.zip"
    output = RUNS / "smolvla_stage_corrections_20261209.zip"
    with ZipFile(old_path) as old, ZipFile(output, "w", ZIP_DEFLATED) as out:
        ownership = {}
        historical = {}
        for row in map(json.loads, old.read("annotations.jsonl").splitlines()):
            if row["split"] == "review":
                continue
            row["origin"] = "historical_geometry"
            if "action_mm" in row:
                row["action_source"] = "historical_controller_plan"
            if row.get("instruction") and row.get("state"):
                episode = row["episode"]
                if episode not in historical:
                    log = read_json(ROOT / row["source_report"])
                    try:
                        _, motion, rotation, offset = scene_parameters(log)
                        historical[episode] = log, motion, rotation, offset
                    except (OSError, ValueError, KeyError):
                        historical[episode] = None
                context = historical[episode]
                if context:
                    log, motion, rotation, offset = context
                    packet = log["observations"][row["observation_index"]]
                    stage, action, _ = make_label(packet["visual"], packet["after"]["joint_median"],
                                                  motion, rotation, offset, model)
                    row.update(stage_label=stage, stage_action_mm=action)
                else:
                    misses["historical_parameters_unavailable"] += 1
            rows.append(row)
            out.writestr(row["image"], old.read(row["image"]))
            for key in ("source_sha256", "next_image_sha256"):
                if key in row:
                    ownership[row[key]] = row["split"]
        for path in sorted(reports.glob("visual_approach_20261209_*.json")):
            log = read_json(path)
            source, profile, rotation, offset = scene_parameters(log)
            target = (observation_target(source) or {}).get("id")
            if target is None:
                target = (source.get("ocr") or {}).get("target_selection", {}).get("recognized_id")
            if target == "acyclovir":
                target = "med_003"
            if target not in TASKS:
                misses["unknown_target"] += 1
            paired = {before["image"].name: ((np.asarray(after["tcp"]) - before["tcp"]) * 10).tolist()
                      for before, after, _, _ in action_windows(log, photos, misses)}
            steps = {basename(step["image"]): step for step in log.get("vla_steps", [])}
            trial = closures.get(path.name, {})
            split = ("test" if path.stem.endswith(("_64945b", "_c54618")) else
                     "val" if path.stem.endswith(("_766d32", "_b8fc04")) else "train")
            episodes.append(dict(episode=path.stem, target=target, split=split, phase=log["phase"],
                                 predictions=len(steps), commands=len(log["commands"]),
                                 closure_passed=closure_passed(trial), held_verified=trial.get("grasp_confirmed") is True,
                                 failure_reason=log.get("failure_reason"), lift_phase=trial.get("phase")))
            for index, packet in enumerate(log["observations"]):
                visual = packet.get("visual", {})
                name = basename(visual.get("image") or packet.get("capture", {}).get("image_path"))
                if not packet.get("integrity", {}).get("valid") or not photos.get(name):
                    misses["invalid_image"] += 1
                    continue
                joints = packet["after"]["joint_median"]
                labels = geometry(visual, matrix, distortion)
                stage, action, decision = "observation_unreliable", None, None
                if labels is not None:
                    stage, action, decision = make_label(visual, joints, profile, rotation, offset, model)
                step = steps.get(name)
                if step:
                    commands = [cmd for cmd in log["commands"]
                                if cmd.get("vla_iteration") == step["iteration"]]
                    if not commands and step["iteration"] < len(log["commands"]):
                        commands = [log["commands"][step["iteration"]]]
                    command = commands[0] if commands else {}
                    plan = command.get("preview", {}).get("coordinate_plan", {}).get("predicted_delta_cm")
                    audit.append(dict(episode=path.stem, image=name, **{k: v for k, v in step.items() if k != "image"},
                                      planned_mm=None if plan is None else [v * 10 for v in plan],
                                      observed_mm=paired.get(name), task_status=command.get("task", {}).get("status"),
                                      teacher_stage=stage, teacher_action_mm=action))
                raw = photos[name].read_bytes()
                digest = sha256(raw).hexdigest()
                if digest in ownership:
                    misses["duplicate_or_reserved"] += 1
                    continue
                ownership[digest] = split
                with Image.open(BytesIO(raw)) as image:
                    if image.size != (640, 480):
                        misses["unexpected_image_shape"] += 1
                        continue
                    marked = encode_centerline(image)
                state = [joints.get(str(j)) for j in range(1, 7)]
                if not np.isfinite(np.asarray(state, dtype=float)).all():
                    misses["invalid_joint_state"] += 1
                    continue
                row = dict(image=f"images/{digest}.jpg", source_sha256=digest, annotated_sha256=sha256(marked).hexdigest(),
                           episode=path.stem, observation_index=index, split=split, target=target, state=state,
                           instruction=TASKS.get(target), robot_context=CONTEXT, labels=labels,
                           stage_label=stage, stage_action_mm=action, origin="20261209", source_image=str(photos[name].relative_to(ROOT)),
                           action_source="geometry_teacher_unexecuted" if action is not None else None)
                if action is not None and target in TASKS:
                    row["action_mm"] = action
                rows.append(row)
                out.writestr(row["image"], marked)
        counts = defaultdict(Counter)
        for r in rows:
            group = counts[r["split"]]
            group["images"] += 1
            group["position_answers"] += bool(r.get("labels", {}) and r["labels"]["box_top_center_in_frame"] and r.get("instruction") and r.get("state"))
            if r["origin"] == "20261209":
                group["new_images"] += 1
                group[r["stage_label"]] += 1
            if r.get("stage_label"):
                r["stage_explanation_en"] = STAGE_EXPLANATIONS[r["stage_label"]]
                group["all_stage_" + r["stage_label"]] += 1
            if "action_mm" in r:
                group[r["action_source"]] += 1
        summary = dict(counts=counts, exclusions=misses, episodes=episodes)
        for name, records in (("annotations.jsonl", rows), ("vla_step_audit.jsonl", audit)):
            out.writestr(name, "".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
        out.writestr("summary.json", json.dumps(summary, indent=2))
    print(json.dumps(counts, indent=2))
    print(f"{len(episodes)} episodes, {len(audit)} VLA predictions, {output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
