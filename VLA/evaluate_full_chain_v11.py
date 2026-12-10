"""Evaluate V1.1 against V1.0 on the same recorded scenes, without hardware I/O."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file, save_file

import train_full_chain_v1 as v1


def crop_similarity(x, y):
    return np.exp(-4 * (1 - np.clip(x @ y.T, -1, 1)))


def choose_candidate(boxes, vision, model, target):
    scores = crop_similarity(v1.normalized(vision), model["vision"]) @ model["weights"]
    index = v1.TARGETS.index(target)
    return boxes[int(scores[:, index].argmax())], scores


def candidate_classification(rows, encoder, output):
    # The detector proposes locations. Only the requested label is used at selection.
    classes = {0: "med_003", 1: "erythromycin", 2: "hydrocortisone_butyrate"}
    examples = []
    cache = {}
    with TemporaryDirectory(dir=output) as staging:
        paths = []
        for row in rows:
            with Image.open(row["image"]) as image:
                for candidate in row.get("candidates", []):
                    label = classes.get(candidate.get("class_id"))
                    rect = candidate.get("xyxy")
                    if not label or not rect:
                        continue
                    x1, y1, x2, y2 = rect
                    if x2 <= x1 or y2 <= y1:
                        continue
                    path = Path(staging) / f"{len(paths)}.jpg"
                    image.crop(rect).convert("RGB").resize((640, 480)).save(path)
                    paths.append(str(path))
                    examples.append((row, rect, label, str(path)))
        for start in range(0, len(paths), 8):
            batch = paths[start:start + 8]
            cache.update(zip(batch, encoder.images(batch)))
    train = [e for e in examples if e[0]["split"] == "train"]
    validation = [e for e in examples if e[0]["split"] == "val"]
    a = v1.normalized(np.stack([cache[p] for _, _, _, p in train]))
    ys = np.eye(len(classes))[[v1.TARGETS.index(label) for _, _, label, _ in train]]
    b = v1.normalized(np.stack([cache[p] for _, _, _, p in validation]))
    expected = [v1.TARGETS.index(label) for _, _, label, _ in validation]

    gram = crop_similarity(a, a)
    choices = []
    for regularization in (.005, .05, .35):
        weights = np.linalg.solve(gram + regularization * np.eye(len(a)), ys)
        hits = int(((crop_similarity(b, a) @ weights).argmax(1) == expected).sum())
        choices.append((hits, weights, regularization))
    hits, weights, regularization = max(choices, key=lambda item: item[0])
    save_file({"vision": torch.from_numpy(a), "weights": torch.from_numpy(weights.astype(np.float32))},
              output / "target_candidates.safetensors")
    model = {k: v.numpy() for k, v in load_file(output / "target_candidates.safetensors").items()}
    predictions = {}
    for row, rect, label, path in examples:
        if row["split"] == "test":
            predictions.setdefault(row["image"], []).append((rect, label, cache[path]))
    replay = []
    for row in rows:
        candidates = predictions.get(row["image"], [])
        if len(row.get("candidates", [])) <= 1 or not candidates or row["split"] != "test":
            continue
        boxes, labels, vision = zip(*candidates)
        rectangle, scores = choose_candidate(boxes, np.stack(vision), model, row["target"])
        options = [dict(rectangle=box, scores=score.tolist(), teacher_class=label)
                   for box, score, label in zip(boxes, scores, labels)]
        selected = next(item for item in options if item["rectangle"] == rectangle)
        point = (np.array(selected["rectangle"][:2]) + selected["rectangle"][2:]) / 2
        ref = row["label"]
        other = [e["xyxy"] for e in row["candidates"] if not np.allclose(e["xyxy"], ref)]
        correct = np.all(point >= ref[:2]) and np.all(point <= ref[2:]) and not any(
            np.all(point >= box[:2]) and np.all(point <= box[2:]) for box in other)
        replay.append(dict(image=Path(row["image"]).name, correct=bool(correct), chosen=selected, options=options))
    return {"train_crops": len(train), "validation_crops": len(validation),
            "validation_correct": hits, "regularization": regularization,
            "multiple_test": len(replay), "multiple_correct": sum(r["correct"] for r in replay),
            "rows": replay}


def near_geometry(rows):
    """Recover pose inputs from raw logs for the geometry-assisted comparison."""
    lookup = {}
    for path in sorted(v1.REPORTS.glob("visual_approach_*.json")):
        report = v1.read(path)
        src = v1.local(report.get("source"))
        if not src:
            continue
        source = v1.read(src)
        for packet in report.get("observations", []):
            image = v1.image_of(packet)
            visual = packet.get("visual") or {}
            if image and visual.get("tcp_board_cm") and visual.get("T_board_object"):
                lookup[(str(src), str(image))] = (report, source, visual)
    for row in rows:
        record = lookup.get((row["scene"], row["image"]))
        if record:
            yield row, record


def near_comparison(rows, previous, output):
    from grasp_approach_policy import approach_decision
    from grasp_medicine import motion_for_box
    from grasp_motion_profile import load_motion_profile

    previous = {r["image"]: r for r in previous if r["task"] == "fine"}
    pairs = []
    for row, (report, source, visual) in near_geometry(rows):
        profile_path = v1.local(report.get("motion_profile"))
        if profile_path is None and report.get("motion_profile"):
            profile_path = v1.CAMERA / Path(report["motion_profile"]).name
        if profile_path and not profile_path.is_file():
            continue
        profile = motion_for_box(load_motion_profile(profile_path), source)
        decision = approach_decision(visual["tcp_board_cm"], visual["T_board_object"], profile,
                                     grasp_offset_board=report.get("grasp_offset_board_cm"))
        vla = previous[row["image"]]
        stage, move = route_near(decision, lambda head: learned_action(output, head, row))
        pairs.append(dict(image=Path(row["image"]).name, expected=row["stage_label"],
                          geometry_stage=stage, v10_stage=vla["predicted_stage"],
                          reference=row["label"], v10=vla["prediction"], v11=move))
    horizontal = [r for r in pairs if r["expected"] == "align_horizontally"]
    return {"evaluated": len(pairs), "horizontal": len(horizontal),
            "v10_horizontal_descents": sum(r["v10"] is not None and r["v10"][2] < -2 for r in horizontal),
            "v11_horizontal_descents": sum(r["v11"] is not None and r["v11"][2] < -2 for r in horizontal),
            "v11_stage_correct": sum(r["expected"] == r["geometry_stage"] for r in pairs),
            "movement_pairs": sum(r["v10"] is not None and r["v11"] is not None for r in pairs),
            "v10_paired_mean_mm": paired_error(pairs, "v10"),
            "v11_paired_mean_mm": paired_error(pairs, "v11"), "rows": pairs}



def route_near(decision, predict):
    if decision["ready"]:
        return "ready_for_closure_check", None
    if decision["phase"].startswith("horizontal_"):
        move = predict("fine_horizontal")
        move[2] = 0.
        return "align_horizontally", move
    if decision["delta_board_cm"][2] > 0:
        return "descend_small_step", predict("fine_descent")
    return "review", None

def learned_action(output, head, row):
    a, state = v1.features(row, output["cache"])
    return v1.infer_head(output["checkpoint"], head, output["metrics"][head]["vision_weight"],
                         a[None], state[None])[0].tolist()


def paired_error(rows, key):
    errors = [np.linalg.norm(np.subtract(r[key], r["reference"])) for r in rows
              if r["v10"] is not None and r["v11"] is not None]
    return float(np.mean(errors)) if errors else None


def hover_comparison(rows, previous):
    """Check whether using observable box position improves the old absolute-pose prediction."""
    location = {}
    for row in rows:
        source = v1.read(Path(row["scene"]))
        geometry = (source.get("geometry") or {}).get("selected") or {}
        center = np.asarray(geometry.get("top_center_base_cm"), dtype=float)
        if center.shape == (3,) and np.isfinite(center).all():
            location[row["image"]] = center * 10
    train = [r for r in rows if r["split"] == "train" and r["image"] in location]
    if not train:
        raise ValueError("No training scenes have registered box centers")
    offset = np.median([np.subtract(r["label"][:3], location[r["image"]]) for r in train], axis=0)
    old = {r["image"]: r for r in previous if r["task"] == "hover"}
    replay = [dict(image=Path(r["image"]).name, reference=r["label"][:3],
                   v10=old[r["image"]]["prediction"][:3], v11=(location[r["image"]] + offset).tolist())
              for r in rows if r["split"] == "test" and r["image"] in location]
    return {"train": len(train), "test": len(replay), "offset_mm": offset.tolist(),
            "v10_error_mm": paired_error(replay, "v10"), "geometry_error_mm": paired_error(replay, "v11"),
            "rows": replay}


def verify_comparison(previous):
    """Check which hold requirement failed and compare with physical clearance evidence."""
    lookup = {}
    for path in v1.REPORTS.glob("grasp_trial_*.json"):
        report = v1.read(path)
        for obs in report.get("observations", []):
            image = v1.image_of(obs)
            if image:
                lookup[str(image)] = report
    replay = []
    for row in previous:
        if row["task"] != "verify":
            continue
        report = lookup.get(row["image"], {})
        evidence = report.get("visual_lift_bottom") or {}
        before, after = evidence.get("before_cm"), evidence.get("after_cm")
        clearance = None if before is None or after is None else after > 0 and after - before > .7
        replay.append(dict(image=Path(row["image"]).name, expected=row["label"], v10=row["prediction"],
                           clearance_rule_passed=clearance,
                           bottom_before_cm=evidence.get("before_cm"), bottom_after_cm=evidence.get("after_cm"),
                           rise_cm=evidence.get("rise_cm"), checks=report.get("verification_checks", {})))
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = v1.read(args.checkpoint / "manifest.json")
    data = v1.read(args.checkpoint / "dataset_manifest.json")
    previous = v1.read(args.checkpoint / "test_predictions.json")
    args.output.mkdir(parents=True, exist_ok=False)
    encoder = v1.Encoder(Path(manifest["base"]), Path(manifest["backbone"]))
    target = [r for r in data if r["task"] == "target"]
    near = [r for r in data if r["task"] == "fine_xyz" and r["split"] == "test"]
    paths = [r["image"] for r in near]
    cache = {}
    for start in range(0, len(paths), 8):
        batch = paths[start:start + 8]
        cache.update(zip(batch, encoder.images(batch)))
    result = {
        "previous": str(args.checkpoint),
        "target": candidate_classification(target, encoder, args.output),
        "hover": hover_comparison([r for r in data if r["task"] == "hover"], previous),
        "fine": near_comparison(near, previous, {"checkpoint": args.checkpoint, "cache": cache,
                                                 "metrics": manifest["metrics"]}),
        "verify": verify_comparison(previous),
        "counts": dict(Counter(r["task"] for r in previous)),
        "for_motion": False,
    }
    v1.write(args.output / "comparison.json", result)
    print({k: {key: value for key, value in v.items() if key != "rows"} for k, v in result.items()
           if isinstance(v, dict)}, flush=True)


if __name__ == "__main__":
    main()
