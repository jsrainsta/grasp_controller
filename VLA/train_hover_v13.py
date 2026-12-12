"""Fit a board-relative hover correction and replay the recorded V1.2 trials."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import train_first_frame_v11 as old
import train_first_frame_v12 as boxes
import train_full_chain_v1 as common
from vla_versions import BOX_DIR, HOVER_DIR


def board_axes(top, up):
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    forward = np.array([top[0], top[1], 0.])
    forward -= up * (forward @ up)
    forward /= np.linalg.norm(forward)
    return np.stack([forward, np.cross(up, forward), up])


def features(goal, top, axes):
    relative = axes @ (np.asarray(goal[:3]) - top)
    return np.r_[1., relative / 20.]


def corrected_goal(goal, center_mm, up, weights):
    top = np.asarray(center_mm, dtype=float)
    axes = board_axes(top, up)
    return np.r_[top + axes.T @ (features(goal, top, axes) @ weights), goal[3]]


def historical_rows():
    seen = set()
    tcp = common.read(common.CAMERA / "calibration_boards/grasp_tcp_hover_candidate_20261105.json")
    offset = np.asarray(tcp["offset_tool_cm"])
    for path in sorted(common.REPORTS.glob("hover_*.json"), reverse=True):
        day = path.name[6:14]
        if day >= "20261211":
            continue
        report = common.read(path)
        source = common.local(report.get("source"))
        if not source or not report.get("hover_motion_completed"):
            continue
        scene = common.read(source)
        geometry = scene.get("geometry", {})
        top = (geometry.get("selected") or {}).get("top_center_base_cm")
        up = geometry.get("table_down_normal_base")
        image = common.image_of(scene)
        state = common.joints(scene)
        target = common.target_of(scene)
        if (not image or image in seen or not state or target not in old.MEDICINES
                or top is None or up is None or not report.get("nominal_hover_cm")):
            continue
        seen.add(image)
        yield dict(image=str(image), state=state, target=target, start=common.xyz_pitch(state, offset),
                   top=(10 * np.asarray(top)).tolist(), up=(-np.asarray(up)).tolist(),
                   reference=(10 * np.asarray(report["nominal_hover_cm"])).tolist(),
                   date=day, source=str(path))


def live_rows():
    for path in sorted((common.CAMERA / "controller_results").glob("*_pipeline.json")):
        row = common.read(path)
        observations = row.get("observations", [])
        if not (row.get("vla_version") == "1.2" and row.get("registered_scene")
                and row.get("hover_xyz_mm_pitch_deg") and row.get("hover_execution_xyz_cm")
                and any(item["stage"] == "hover_observation" for item in observations)
                and "photo_20261211" in observations[0]["image"]):
            continue
        source = Path(row["registered_scene"])
        scene = common.read(source)["scene_registration"]["nominal_scene_geometry"]
        top = 10 * np.asarray(scene["box_top_center_base_cm"])
        up = -np.asarray(scene["support_down_normal_base"])
        up /= np.linalg.norm(up)
        yield dict(image=observations[0]["image"], target=row["target"]["id"], top=top.tolist(),
                   up=up.tolist(), reference=(top + 30 * up).tolist(),
                   old=row["hover_xyz_mm_pitch_deg"], source=str(path))


def errors(rows, weights=None):
    result = []
    for row in rows:
        goal = row["old"]
        if weights is not None:
            goal = corrected_goal(goal, row["top"], row["up"], weights)
        axes = board_axes(row["top"], row["up"])
        error = axes @ (np.asarray(goal[:3]) - row["reference"])
        result.append(error)
    return np.asarray(result)


def metrics(error):
    return dict(count=len(error), mean_mm=float(np.linalg.norm(error, axis=1).mean()),
                axis_mae_mm=np.abs(error).mean(0).tolist(),
                median_forward_mm=float(np.median(error[:, 0])),
                overforward_10_mm=int((error[:, 0] > 10).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name(HOVER_DIR))
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(args.root / "hf-cache"))
    training = args.root / "training"
    output = args.output
    first = training / "V1.1_first_frame_20261210_run2"
    box_path = training / BOX_DIR
    meta = common.read(first / "evaluation.json")
    box_meta = common.read(box_path / "evaluation.json")
    encoder = boxes.GridEncoder(Path(meta["base"]), Path(meta["backbone"]))
    box_head = boxes.Dense(box_meta["width"]).cuda().eval()
    box_head.load_state_dict(load_file(box_path / "box_head.safetensors"))
    hover = old.Predictor(meta["channels"], 13, 4).cuda().eval()
    hover.load_state_dict(load_file(first / "hover.safetensors"))
    rows = list(historical_rows())
    accepted = []
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            images = [row["image"] for row in batch]
            relative = box_meta["relative"]
            scores, predictions = boxes.decode(box_head(encoder.features(images, relative=relative)),
                                              relative=relative)
            keep, selected = [], {}
            for row, image, score, pred in zip(batch, images, scores, predictions):
                index = old.MEDICINES.index(row["target"])
                box = pred[index]
                if score[index] >= box_meta["threshold"] and np.all(box[2:] > box[:2]):
                    keep.append(row)
                    selected[image] = box / old.SIZE
            if keep:
                paths = [row["image"] for row in keep]
                cache = dict(zip(paths, encoder.images(paths)))
                goals = old.hover_eval(hover, old.hover_input(keep, cache, selected), keep,
                                       meta["hover_center"], meta["hover_scale"])
                for row, goal in zip(keep, goals):
                    accepted.append(dict(row, old=goal.tolist()))
            print(f"Encoded {min(start + 8, len(rows))}/{len(rows)}", flush=True)

    train = [row for row in accepted if row["date"] < "20261207"]
    validation = [row for row in accepted if row["date"] == "20261207"]
    test = [row for row in accepted if row["date"] == "20261209"]
    replay = list(live_rows())
    design, labels = [], []
    for row in train:
        axes = board_axes(row["top"], row["up"])
        design.append(features(row["old"], row["top"], axes))
        labels.append(axes @ (np.asarray(row["reference"]) - row["top"]))
    design = np.asarray(design)
    candidates = []
    for penalty in (1., 10., 100.):
        weights = np.linalg.solve(design.T @ design + np.diag([0., penalty, penalty, penalty]),
                                  design.T @ labels)
        candidates.append((metrics(errors(validation, weights))["mean_mm"], penalty, weights))
    _, penalty, weights = min(candidates, key=lambda item: item[0])
    cohorts = {"validation": validation, "test": test, "live_replay": replay}
    results = {key: {"old": metrics(errors(group)), "new": metrics(errors(group, weights)),
                     "rows": [dict(row, new=corrected_goal(row["old"], row["top"], row["up"], weights).tolist())
                              for row in group]} for key, group in cohorts.items()}
    output.mkdir(exist_ok=False)
    common.write(output / "hover_calibration.json", {"weights": weights.tolist(), "penalty": penalty})
    common.write(output / "evaluation.json", {"historical_candidates": len(rows), "train": train, **results})
    for key, value in results.items():
        print(key, value["old"], value["new"], flush=True)


if __name__ == "__main__":
    main()
