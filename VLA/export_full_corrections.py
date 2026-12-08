"""Audit every historical box correction and export grouped train/validation/test data."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import math
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image
from export_demos import ROOT, TASKS, action_windows, basename, checked_image, closure_passed, read_json


def horizontal_class(action):
    return "positive" if action[0] >= .2 else "negative" if action[0] <= -.2 else "near_zero"


def add_horizontal_holdouts(rows):
    """Keep historical test dates held out and add independent horizontal episodes."""
    candidates = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and row["target"] == "med_003":
            candidates[row["episode"]].append(row)
    directions = {
        episode: Counter(horizontal_class(r["action_cm"]) for r in group)
        for episode, group in candidates.items()
    }
    lateral = [episode for episode, counts in directions.items()
               if counts["positive"] or counts["negative"]]
    pairs = [
        (a, b) for a, b in combinations(sorted(lateral), 2)
        if candidates[a][0]["day"] != candidates[b][0]["day"]
        and all(directions[a][key] + directions[b][key] for key in ("positive", "negative"))
    ]
    options = []
    for val, test in combinations(pairs, 2):
        if set(val) & set(test):
            continue
        held = set(val + test)
        train = sum((directions[e] for e in lateral if e not in held), Counter())
        if min(train["positive"], train["negative"]) < 2:
            continue
        a, b = (sum((directions[e] for e in part), Counter()) for part in (val, test))
        coverage = min(a["positive"], a["negative"], b["positive"], b["negative"])
        options.append((coverage, min(train["positive"], train["negative"]), val, test))
    if not options:
        raise ValueError("Not enough independent positive and negative X episodes")
    _, _, val, test = max(options)
    for row in rows:
        if row["episode"] in val:
            row["split"] = "val"
        elif row["episode"] in test:
            row["split"] = "test"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lateral", action="store_true", help="Build the audited horizontal correction dataset")
    lateral = parser.parse_args().lateral
    camera = ROOT / "k210_camera"
    reports = camera / "vision_grasp_results"
    images = {}
    for path in sorted((camera / "vision_grasp_images").rglob("*.jpg")):
        images[path.name] = None if path.name in images else path
    closures = defaultdict(list)
    for path in sorted(reports.glob("grasp_trial_*.json")):
        trial = read_json(path)
        closures[basename(trial.get("source"))].append(trial)
    reasons, cache, rows, photos = Counter(), {}, [], {}
    approaches = sorted(reports.glob("visual_approach_*.json"))
    for path in approaches:
        report = read_json(path)
        trials = closures[path.name]
        ids = {o.get("capture", {}).get("target_id") for o in report.get("observations", [])}
        ids.update(t.get("target_id") for t in trials)
        ids.discard(None)
        ids = {"med_003" if value == "acyclovir" else value for value in ids}
        if len(ids) != 1 or not ids <= TASKS.keys():
            reasons["unknown_conflicting_or_out_of_scope_reports"] += 1
            continue
        if report.get("seed_approach"):
            reasons["resumed_reports"] += 1
            continue
        target = ids.pop()
        closed = any(closure_passed(t) for t in trials)
        complete = report.get("completed") is True
        for before, after, plan, _ in action_windows(report, images, reasons):
            actual = [b - a for a, b in zip(before["tcp"], after["tcp"])]
            gap = math.dist(plan, actual)
            agrees = sum(a * b for a, b in zip(plan, actual)) > 0
            verified = gap <= .75 and agrees
            if lateral and horizontal_class(plan) != "near_zero":
                verified = verified and abs(actual[0]) >= .2 and plan[0] * actual[0] > 0
            if not (verified or (not lateral and (closed or complete))):
                reasons["unverified_step_disagrees_with_observation"] += 1
                continue
            joints = [before["joints"].get(str(j)) for j in range(1, 7)]
            hashes = [checked_image(o["image"], cache) for o in (before, after)]
            if not all(hashes) or hashes[0] == hashes[1] or not all(
                isinstance(x, (int, float)) and math.isfinite(x) for x in joints
            ):
                reasons["invalid_image_or_joints"] += 1
                continue
            with Image.open(before["image"]) as image:
                if image.size != (640, 480) or image.mode != "RGB":
                    reasons["unexpected_image_shape"] += 1
                    continue
            quality = "closure" if closed else "completed" if complete else "partial"
            photos[hashes[0]] = before["image"]
            rows.append(dict(episode=path.stem, day=before["time"].date().isoformat(),
                             target=target, task=TASKS[target], state=joints, action_cm=plan,
                             estimated_xyz_cm=actual, gap_cm=gap, quality=quality,
                             image_sha256=hashes[0], next_image_sha256=hashes[1],
                             observed_at=before["time"].isoformat()))

    # Hold out the two most recent dates per medicine. The original December 4
    # acyclovir comparison stays out of training and checkpoint selection.
    dates = defaultdict(set)
    for row in rows:
        dates[row["target"]].add(row["day"])
    for row in rows:
        days = sorted(dates[row["target"]])
        row["split"] = "train"
        if len(days) >= 2 and row["day"] == days[-1]:
            row["split"] = "test"
        elif len(days) >= 3 and row["day"] == days[-2]:
            row["split"] = "val"
        if row["target"] == "med_003" and row["day"] == "2026-12-04":
            row["split"] = "test"
    if lateral:
        add_horizontal_holdouts(rows)
    kept, occupied = [], set()
    for split in ("test", "val", "train"):
        groups = defaultdict(list)
        for row in rows:
            if row["split"] == split:
                groups[row["episode"]].append(row)
        hashes_in_split, input_seen = set(), set()
        for episode in sorted(groups):
            group = groups[episode]
            hashes = {r[k] for r in group for k in ("image_sha256", "next_image_sha256")}
            if hashes & occupied:
                reasons["cross_split_episodes"] += 1
                continue
            for row in group:
                if row["image_sha256"] in input_seen:
                    reasons["duplicate_inputs"] += 1
                    continue
                input_seen.add(row["image_sha256"])
                kept.append(row)
            hashes_in_split.update(hashes)
        occupied.update(hashes_in_split)
    summary = {"approach_reports": len(approaches), "counts": {}, "excluded": dict(reasons)}
    for split in ("train", "val", "test"):
        part = [r for r in kept if r["split"] == split]
        if not part:
            raise ValueError(f"empty {split}")
        summary["counts"][split] = dict(
            steps=len(part), episodes=len({r["episode"] for r in part}),
            targets=dict(Counter(r["target"] for r in part)),
            quality=dict(Counter(r["quality"] for r in part)),
            x_mm=dict(Counter(horizontal_class(r["action_cm"]) for r in part)),
        )
        if lateral:
            x_counts = summary["counts"][split]["x_mm"]
            if set(x_counts) != {"positive", "negative", "near_zero"}:
                raise ValueError(f"{split} lost coverage after deduplication: {x_counts}")
            summary["counts"][split]["x_by_target"] = {
                target: dict(Counter(horizontal_class(r["action_cm"]) for r in part if r["target"] == target))
                for target in sorted({r["target"] for r in part})
            }
    output = ROOT / "VLA/runs" / ("smolvla_lateral_corrections.zip" if lateral else "smolvla_full_corrections.zip")
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for digest in sorted({row["image_sha256"] for row in kept}):
            archive.write(photos[digest], f"images/{digest}.jpg")
        archive.writestr("samples.jsonl", "".join(json.dumps(row) + "\n" for row in kept))
        archive.writestr("audit.json", json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(output.name, output.stat().st_size, sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
