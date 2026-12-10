"""Fit and replay the V1.0 grasp policy from archived observations. No robot I/O."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
CAMERA = ROOT / "k210_camera"
REPORTS = CAMERA / "vision_grasp_results"
NEAR = ROOT / "VLA/runs/smolvla_stage_corrections_20261209.zip"
sys.path.insert(0, str(CAMERA))
from fit_grasp_handeye import robot_frame, nominal_model

TARGETS = ("med_003", "erythromycin", "hydrocortisone_butyrate", "omeprazole")
STAGES = ("align_horizontally", "descend_small_step", "ready_for_closure_check",
          "observation_unreliable")
CLASSES = {"fine_stage": 4, "verify": 2}
MEDICINE_NAMES = dict(zip(("阿昔洛韦乳膏", "红霉素软膏", "丁酸氢化可的松乳膏"), TARGETS[:3]))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def local(value):
    if not value:
        return None
    path = Path(value)
    if path.is_file():
        return path.resolve()
    for parent in (REPORTS, CAMERA / "calibration_boards",
                   CAMERA / "vision_grasp_images" / path.parent.name):
        candidate = parent / path.name
        if candidate.is_file():
            return candidate
    return None


def joints(observation):
    positions = (observation.get("after") or {}).get("joint_median") or {}
    return [positions[str(i)] for i in range(1, 7)] if len(positions) == 6 else None


def image_of(observation):
    return local(observation.get("image") or (observation.get("visual") or {}).get("image"))


def target_of(source):
    target = (source.get("detection") or {}).get("target") or {}
    recognized = ((source.get("ocr") or {}).get("target_selection") or {}).get("recognized_id")
    value = target.get("id") or recognized
    return {"acyclovir": "med_003", "hydrocortisone": "hydrocortisone_butyrate"}.get(value, value)


def xyz_pitch(positions, offset):
    frame = robot_frame(dict(enumerate(positions, 1)), nominal_model(), "pitch_tool")
    xyz = 10 * (frame[:3, 3] + frame[:3, :3] @ offset)
    return [*xyz, np.degrees(np.arctan2(frame[2, 0], frame[2, 2]))]


def collect():
    rows = []
    assigned = defaultdict(set)

    def add(task, scene, target, image, state, label, previous=None, previous_state=None, **extra):
        if image is not None and state is not None and target in TARGETS:
            rows.append(dict(task=task, scene=scene, target=target, image=str(image),
                             state=state, label=np.asarray(label).tolist(),
                             previous=str(previous) if previous else None,
                             previous_state=previous_state, **extra))

    image_scenes = {}
    for path in REPORTS.glob("visual_approach_*.json"):
        report = read(path)
        src = local(report.get("source"))
        if src:
            for obs in report.get("observations", []):
                name = (obs.get("visual") or {}).get("image") or obs.get("image")
                if name:
                    image_scenes[Path(name).name] = src

    with ZipFile(NEAR) as archive:
        for line in archive.read("annotations.jsonl").splitlines():
            entry = json.loads(line)
            path = local(entry.get("source_report"))
            image = local(entry.get("source_image"))
            src = local(read(path).get("source")) if path else None
            src = src or (image_scenes.get(image.name) if image else None)
            scene = str(src) if src else entry["episode"]
            assigned[scene].add(entry["split"])
            if image and sha256(image.read_bytes()).hexdigest() != entry["source_sha256"]:
                raise ValueError(f"Image differs from archived reference: {image}")
            target = target_of(read(src)) if src else entry.get("target")
            args = scene, target, image, entry.get("state")
            stage = entry.get("stage_label")
            if stage in STAGES:
                add("fine_stage", *args, STAGES.index(stage), stage_label=stage)
            if entry.get("stage_action_mm") is not None:
                add("fine_xyz", *args, entry["stage_action_mm"], stage_label=stage)

    for path in sorted(REPORTS.glob("*registered.json")):
        src = read(path)
        detection = src.get("detection") or {}
        geo = src.get("geometry") or {}
        selected = geo.get("selected") or {}
        obj = detection.get("selected") or {}
        box = obj.get("xyxy")
        if box is None and selected.get("corners_pixel"):
            corners = np.asarray(selected["corners_pixel"])
            if corners.shape == (4, 2):
                box = np.r_[corners.min(0), corners.max(0)].tolist()
        if box is not None and len(box) == 4 and np.isfinite(box).all():
            identified = detection.get("boxes", [])
            add("target", str(path.resolve()), target_of(src), local(src.get("image")),
                joints(src), box, candidates=identified)

    for path in sorted(REPORTS.glob("hover_*.json")):
        hover = read(path)
        src_path = local(hover.get("source"))
        tcp = local(hover.get("tcp_profile"))
        caps = hover.get("captures") or []
        if src_path and tcp and caps and hover.get("hover_motion_completed") and hover.get("near_tracking_accepted"):
            src = read(src_path)
            final = joints(caps[-1])
            if final:
                add("hover", str(src_path), target_of(src), local(src.get("image")), joints(src),
                    xyz_pitch(final, np.asarray(read(tcp)["offset_tool_cm"])))

    for path in sorted(REPORTS.glob("grasp_trial_*.json")):
        trial = read(path)
        approach = local(trial.get("source"))
        obs = trial.get("observations") or []
        if not approach or not obs:
            continue
        src = local(read(approach).get("source"))
        if not src:
            continue
        scene, target = str(src), target_of(read(src))
        first = obs[0]
        if trial.get("lift_plan") and trial.get("jaw_target") is not None:
            add("close", scene, target, image_of(first), joints(first), [trial["jaw_target"]])
        lift = trial.get("lift_plan") or {}
        delta = lift.get("predicted_delta_cm")
        if delta and (trial.get("lift_joint_feedback") or trial.get("verification_checks")):
            add("lift", scene, target, image_of(first), joints(first), np.asarray(delta) * 10)
        if len(obs) < 2 or not (trial.get("lift_joint_feedback") or trial.get("verification_checks")):
            continue
        last = obs[-1]
        if not last.get("reused_from_approach") and image_of(first) and joints(first):
            add("verify", scene, target, image_of(last), joints(last),
                int(trial.get("grasp_confirmed") is True), previous=image_of(first),
                previous_state=joints(first))

    # Keep previous holdouts intact, and keep byte-identical observations on one side.
    parent = {row["scene"]: row["scene"] for row in rows}

    def root(scene):
        while parent[scene] != scene:
            scene = parent[scene]
        return scene

    seen = {}
    for row in rows:
        for key in ("image", "previous"):
            if row[key]:
                digest = sha256(Path(row[key]).read_bytes()).hexdigest()
                first = seen.setdefault(digest, row["scene"])
                parent[root(row["scene"])] = root(first)
        if row["task"] == "target":
            row["image_sha256"] = sha256(Path(row["image"]).read_bytes()).hexdigest()

    groups = defaultdict(set)
    for scene in parent:
        groups[root(scene)].update(assigned[scene])
    for row in rows:
        group = root(row["scene"])
        known = groups[group]
        # Earlier-trained examples cannot enter an honest test set.
        bucket = int(sha256(Path(group).name.encode()).hexdigest()[:8], 16) % 10
        row["group"] = Path(group).name
        row["split"] = ("train" if "train" in known else "test" if "test" in known else
                        "val" if "val" in known else ("val", "test")[bucket] if bucket < 2 else "train")
        row["prior_split_conflict"] = len(known) > 1
    unique = {}
    for row in rows:
        key = (row["task"], row["target"], row["group"], row["image"], row["previous"])
        unique.setdefault(key, row)
    return list(unique.values())


class Encoder:
    def __init__(self, base, backbone):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        cfg = PreTrainedConfig.from_pretrained(base, local_files_only=True)
        cfg.vlm_model_name = str(backbone)
        cfg.load_vlm_weights = False
        cfg.device = "cpu"
        model = SmolVLAPolicy.from_pretrained(base, config=cfg, local_files_only=True, strict=True)
        self.model = model.requires_grad_(False).eval().cuda()
        self.vision = model.model.vlm_with_expert

    @torch.inference_mode()
    def images(self, paths):
        pixels = []
        for path in paths:
            with Image.open(path) as image:
                pixels.append(torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1))
        camera = "observation.images.k210"
        batch = {camera: torch.stack(pixels).cuda().float().div_(255)}
        images, _ = self.model.prepare_images(batch)
        embedding = self.vision.embed_image(images[0]).float()
        side = int(embedding.shape[1] ** .5)
        if side * side != embedding.shape[1]:
            raise ValueError(f"Unexpected vision token count: {embedding.shape}")
        grid = embedding.transpose(1, 2).reshape(len(paths), -1, side, side)
        pooled = torch.nn.functional.adaptive_avg_pool2d(grid, (4, 4))
        return pooled.flatten(1).cpu().numpy()


def features(row, cache):
    state = (np.asarray(row["state"]) - 500) / 150
    extra = [state, np.eye(len(TARGETS))[TARGETS.index(row["target"])]]
    image = cache[row["image"]]
    if row["previous"]:
        extra += [(np.asarray(row["previous_state"]) - 500) / 150]
        image = np.r_[image, image - cache[row["previous"]]]
    return image, np.concatenate(extra)


def normalized(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True).clip(1e-6)


def kernel(a, s, b, t, vision_weight):
    dot = normalized(a) @ normalized(b).T
    vision = np.exp(-4 * (1 - np.clip(dot, -1, 1)))
    state = np.exp(-np.square(s[:, None] - t[None, :]).sum(-1) / 3)
    return (1 - vision_weight) * state + vision_weight * vision * (.5 + .5 * state)


def metric(task, truth, pred):
    if task in CLASSES:
        correct = pred == truth
        return {"accuracy": float(correct.mean()),
                "balanced_accuracy": float(np.mean([correct[truth == j].mean() for j in np.unique(truth)])),
                "confusion": [[int(((truth == i) & (pred == j)).sum()) for j in range(CLASSES[task])]
                              for i in range(CLASSES[task])]}
    delta = pred - truth
    if task == "target":
        center = (pred[:, :2] + pred[:, 2:]) / 2
        expected = (truth[:, :2] + truth[:, 2:]) / 2
        tl, br = np.maximum(pred[:, :2], truth[:, :2]), np.minimum(pred[:, 2:], truth[:, 2:])
        intersection = np.prod(np.clip(br - tl, 0, None), axis=1)
        total = np.prod(np.clip(pred[:, 2:] - pred[:, :2], 0, None), axis=1)
        total += np.prod(truth[:, 2:] - truth[:, :2], axis=1) - intersection
        return {"mean_center_error_px": float(np.linalg.norm(center - expected, axis=1).mean()),
                "mean_iou": float((intersection / total.clip(1e-6)).mean()),
                "center_inside": int(((center >= truth[:, :2]) & (center <= truth[:, 2:])).all(1).sum())}
    result = {"mean_error": float(np.linalg.norm(delta[:, :3], axis=1).mean()),
              "mean_absolute_axes": np.abs(delta).mean(0).tolist()}
    if task == "fine_xyz":
        active = np.abs(truth[:, 2]) > .25
        result["z_direction_correct"] = int((np.sign(pred[active, 2]) == np.sign(truth[active, 2])).sum())
        result["z_direction_samples"] = int(active.sum())
    return result


def infer_head(out, task, weight, a, s):
    head = {k: v.numpy() for k, v in load_file(out / f"{task}.safetensors").items()}
    return kernel(a, s, head["vision"], head["state"], weight) @ head["weights"] + head["center"]


def fit(task, rows, cache, out, model_name=None, balanced=False):
    sets = {s: [row for row in rows if row["split"] == s] for s in ("train", "val", "test")}
    if not all(sets.values()):
        return {"counts": {s: len(r) for s, r in sets.items()}, "status": "split_missing"}, []
    data = {}
    for split, subset in sets.items():
        a, s = map(np.stack, zip(*(features(r, cache) for r in subset)))
        y = np.array([r["label"] for r in subset])
        data[split] = a, s, y
    a, s, y = data["train"]
    category = CLASSES.get(task)
    target = np.eye(category)[y] if category else y
    center = target.mean(0)
    class_weight = np.ones(len(y))
    if category and balanced:
        counts = Counter(y)
        class_weight = np.array([len(y) / (len(counts) * counts[label]) for label in y])
    best = None
    for vw in (0., .35, .7, 1.0):
        gram = kernel(a, s, a, s, vw)
        av, sv, yv = data["val"]
        cross = kernel(av, sv, a, s, vw)
        for ridge in (.005, .05, .35):
            weight = np.linalg.solve(gram + ridge * np.diag(1 / class_weight), target - center)
            p = cross @ weight + center
            m = metric(task, yv, p.argmax(1) if category else p)
            score = -m["balanced_accuracy"] if category else m.get("mean_center_error_px", m.get("mean_error"))
            if best is None or score < best[0]:
                best = score, vw, ridge, weight, m
    _, vw, ridge, weight, vm = best
    at, st, yt = data["test"]
    p = kernel(at, st, a, s, vw) @ weight + center
    p = p.argmax(1) if category else p
    baseline = []
    for row in sets["test"]:
        options = [r["label"] for r in sets["train"] if r["target"] == row["target"]]
        options = np.asarray(options if options else y)
        baseline.append(Counter(options.tolist()).most_common(1)[0][0] if category else np.median(options, 0))
    result = {"counts": {k: len(v) for k, v in sets.items()},
              "validation": vm, "test": metric(task, yt, p), "test_constant_by_target": metric(task, yt, np.array(baseline)),
              "vision_weight": vw, "ridge": ridge,
              "target_counts": {split: Counter(row["target"] for row in subset) for split, subset in sets.items()}}
    if category:
        result["label_counts"] = {k: Counter(map(int, d[2])) for k, d in data.items()}
    if task == "fine_xyz":
        lateral = np.array([r.get("stage_label") == STAGES[0] for r in sets["test"]])
        result["horizontal_only_test"] = {
            "samples": int(lateral.sum()), "predicts_descent_over_2_mm": int((p[lateral, 2] < -2).sum())}
    if task == "target":
        multi = [i for i, row in enumerate(sets["test"]) if len(row.get("candidates", [])) > 1]
        only_target = 0
        for i in multi:
            point = (p[i, :2] + p[i, 2:]) / 2
            in_target = ((point >= yt[i, :2]) & (point <= yt[i, 2:])).all()
            other_boxes = [b["xyxy"] for b in sets["test"][i]["candidates"]
                           if b.get("xyxy") and not np.allclose(b["xyxy"], yt[i])]
            in_other = any(np.all(point >= b[:2]) and np.all(point <= b[2:]) for b in other_boxes)
            only_target += int(in_target and not in_other)
        result["multiple_detections_test"] = {"samples": len(multi), "center_in_target_only": only_target}
    save_file({k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in
               dict(vision=a, state=s, weights=weight, center=center).items()}, out / f"{model_name or task}.safetensors")
    return result, [{**r, "prediction": value.tolist()} for r, value in zip(sets["test"], p)]


def fingerprint(path):
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--predict", type=Path, help="JSON observation using the schema described in the handoff")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if args.predict:
        manifest = read(args.output / "manifest.json")
        row = read(args.predict)
        if "medicine" in row:
            row["target"] = MEDICINE_NAMES.get(row["medicine"], row["medicine"])
        rows = manifest["metrics"].get(row["task"], {}).get("target_counts")
        if row["task"] == "fine":
            rows = manifest["metrics"]["fine_stage"]["target_counts"]
        if not rows or row.get("target") not in rows["train"]:
            parser.error("该药品和阶段没有可用的训练权重")
        encoder = Encoder(Path(manifest["base"]), Path(manifest["backbone"]))
        paths = [row["image"]] + ([row["previous"]] if row.get("previous") else [])
        row.setdefault("previous", None)
        a, s = features(row, dict(zip(paths, encoder.images(paths))))
        task = row["task"]
        metrics = manifest["metrics"]
        if task == "fine":
            label = infer_head(args.output, "fine_stage", metrics["fine_stage"]["vision_weight"], a[None], s[None])[0].argmax()
            if label < 2:
                head = ("fine_horizontal", "fine_descent")[label]
                move = infer_head(args.output, head, metrics[head]["vision_weight"], a[None], s[None])[0]
                if label == 0:
                    move[2] = 0
                move = move.tolist()
            else:
                move = None
            print(json.dumps({"stage": STAGES[label], "delta_base_mm": move, "for_motion": False}))
            return
        p = infer_head(args.output, task, metrics[task]["vision_weight"], a[None], s[None])[0]
        print(json.dumps({"task": task, "prediction": int(p.argmax()) if task in CLASSES else p.tolist(),
                          "for_motion": False}, ensure_ascii=False))
        return
    rows = collect()
    print({task: Counter(row["split"] for row in rows if row["task"] == task)
           for task in sorted({row["task"] for row in rows})}, flush=True)
    if args.inspect:
        print(Counter((r["task"], r["target"]) for r in rows))
        return
    if not args.base or not args.backbone:
        parser.error("训练需要 --base 和 --backbone")
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "dataset_manifest.json", rows)
    encoder = Encoder(args.base, args.backbone)
    cache = {}
    paths = sorted({p for r in rows for p in (r["image"], r["previous"]) if p})
    for start in range(0, len(paths), 8):
        batch = paths[start:start + 8]
        cache.update(zip(batch, encoder.images(batch)))
        if start % 80 == 0:
            print(f"image features: {min(start + 8, len(paths))}/{len(paths)}", flush=True)
    report, predictions = {}, []
    for task in sorted({r["task"] for r in rows}):
        report[task], replay = fit(task, [r for r in rows if r["task"] == task], cache, args.output,
                                   balanced=task in CLASSES)
        predictions.extend(replay)
        print(task, report[task], flush=True)
    for head, stage in zip(("fine_horizontal", "fine_descent"), STAGES[:2]):
        report[head], _ = fit("fine_xyz", [r for r in rows if r["task"] == "fine_xyz" and
                                         r["stage_label"] == stage], cache, args.output, model_name=head)
    routed = []
    for row in [r for r in rows if r["task"] == "fine_xyz" and r["split"] == "test"]:
        a, state = features(row, cache)
        label = infer_head(args.output, "fine_stage", report["fine_stage"]["vision_weight"],
                           a[None], state[None])[0].argmax()
        move = None
        if label < 2:
            head = ("fine_horizontal", "fine_descent")[label]
            move = infer_head(args.output, head, report[head]["vision_weight"], a[None], state[None])[0]
            if label == 0:
                move[2] = 0
        routed.append({**row, "task": "fine", "prediction": move.tolist() if move is not None else None,
                       "predicted_stage": STAGES[label]})
    active = [row for row in routed if row["prediction"] is not None]
    horizontal = [row for row in routed if row["stage_label"] == STAGES[0]]
    report["fine"] = {"movement_predictions": len(active), "samples": len(routed),
                      "movement_metrics": metric("fine_xyz", np.array([r["label"] for r in active]),
                                                 np.array([r["prediction"] for r in active])),
                      "horizontal_only_samples": len(horizontal),
                      "horizontal_predicts_descent_over_2_mm": sum(r["prediction"] is not None and
                                                                  r["prediction"][2] < -2 for r in horizontal)}
    predictions.extend(routed)
    write(args.output / "test_predictions.json", predictions)
    complete = defaultdict(list)
    for row in predictions:
        complete[row["group"]].append(row)
    write(args.output / "held_out_chain_replays.json",
          {group: replay for group, replay in complete.items()
           if {"target", "hover", "fine", "close", "lift", "verify"}.issubset(
               {row["task"] for row in replay})})
    write(args.output / "manifest.json",
          {"version": "V1.0", "base": str(args.base), "backbone": str(args.backbone),
           "base_weights_sha256": fingerprint(args.base / "model.safetensors"),
           "targets": TARGETS, "fine_stages": STAGES, "metrics": report,
           "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
           "image_count": len(paths), "for_motion": False})


if __name__ == "__main__":
    main()
