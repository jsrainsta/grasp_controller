"""Build a portable, offline review set from completed close/approach journals."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil

from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
TASKS = {
    "med_003": "align the open gripper with the acyclovir cream box",
    "acyclovir": "align the open gripper with the acyclovir cream box",
    "erythromycin": "align the open gripper with the erythromycin ointment box",
    "hydrocortisone_butyrate": "align the open gripper with the hydrocortisone butyrate cream box",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def basename(value):
    return Path(str(value or "").replace("\\", "/")).name


def stamp(value):
    try:
        result = datetime.fromisoformat(value)
        return result if result.utcoffset() is not None else None
    except (ValueError, TypeError):
        return None


def closure_passed(trial):
    commands = trial.get("commands", [])
    close = commands[0] if commands else {}
    targets = close.get("request", {}).get("targets", [])
    samples = trial.get("jaw_samples", [])
    band = trial.get("loaded_observation_band", [])
    return (
        close.get("task", {}).get("status") == "reached"
        and len(targets) == 1 and targets[0].get("id") == 1
        and len(samples) >= 4 and len(band) == 2
        and all(band[0] <= sample <= band[1] for sample in samples)
        and max(samples) - min(samples) <= 3
    )


def vector(value):
    if isinstance(value, list) and len(value) == 3 and all(
        isinstance(number, (int, float)) and math.isfinite(number) for number in value
    ):
        return value
    return None


def photo_state(packet, images):
    visual = packet.get("visual", {})
    initial = packet.get("before", {})
    state = packet.get("after", {})
    start = stamp(initial.get("received_at"))
    taken = stamp(state.get("received_at"))
    image = images.get(basename(visual.get("image") or packet.get("capture", {}).get("image_path")))
    tcp = vector(visual.get("tcp_base_cm"))
    if not (packet.get("integrity", {}).get("valid") is True and image and start and taken
            and start <= taken and tcp):
        return None
    return {"start": start, "time": taken, "image": image, "tcp": tcp,
            "joints": state.get("joint_median", {})}


def completion(command):
    corrections = command.get("joint_feedback_corrections", [])
    task = corrections[-1].get("task", {}) if corrections else command.get("task", {})
    feedback = task.get("position_feedback", {})
    return task, stamp(feedback.get("observed_at") or task.get("updated_at"))


def precedes(observation, started, command):
    overlap_s = (observation["time"] - started).total_seconds()
    if overlap_s <= 0:
        return True
    start_joints = command.get("start_joint_positions", {})
    joints = observation["joints"]
    return overlap_s <= 3 and all(
        joint in start_joints and joint in joints and abs(start_joints[joint] - joints[joint]) <= 2
        for joint in ("1", "2", "3", "4", "5", "6")
    )


def action_windows(approach, images, reasons):
    observations = []
    for packet in approach.get("observations", []):
        observed = photo_state(packet, images)
        if observed:
            observations.append(observed)
    observations.sort(key=lambda observation: observation["time"])
    commands = approach.get("commands", [])
    for index, command in enumerate(commands):
        task = command.get("task", {})
        started = stamp(task.get("created_at"))
        last_task, finished = completion(command)
        if task.get("status") != "reached" or last_task.get("status") != "reached" or not (
            started and finished and started <= finished
        ):
            reasons["motion_has_no_confirmed_time_window"] += 1
            continue
        previous_end = None
        if index:
            _, previous_end = completion(commands[index - 1])
        following_start = None
        if index + 1 < len(commands):
            following_start = stamp(commands[index + 1].get("task", {}).get("created_at"))
        before = next((o for o in reversed(observations)
                       if o["start"] <= started and precedes(o, started, command)), None)
        after = next((o for o in observations if o["start"] > finished), None)
        # The Pi and PC have separate clocks. A near overlap can be reconciled
        # with the explicitly logged start joints of the adjacent command.
        if before and index and previous_end and before["start"] <= previous_end:
            before = None
        if after and following_start and not precedes(after, following_start, commands[index + 1]):
            after = None
        if not (before and after and (not index or previous_end)
                and (index == len(commands) - 1 or following_start)
                and before["image"] != after["image"]):
            reasons["no_unique_observation_window"] += 1
            continue
        plan = command.get("preview", {}).get("coordinate_plan", {})
        intended = vector(plan.get("predicted_delta_cm"))
        if intended is None:
            reasons["no_planned_tcp_delta"] += 1
            continue
        yield before, after, intended, command


def checked_image(path, cache):
    if path not in cache:
        try:
            with Image.open(path) as image:
                if image.format != "JPEG":
                    raise ValueError("expected JPEG")
                image.load()
            cache[path] = sha256(path.read_bytes()).hexdigest()
        except (OSError, ValueError):
            cache[path] = None
    return cache[path]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "VLA/data")
    args = parser.parse_args()
    camera = args.project / "k210_camera"
    reports = camera / "vision_grasp_results"
    images = {}
    for path in sorted((camera / "vision_grasp_images").rglob("*.jpg")):
        images[path.name] = None if path.name in images else path
    trials = sorted(reports.glob("grasp_trial_*.json"))
    if not trials:
        parser.error(f"no grasp trials in {reports}")
    output = args.output
    (output / "images").mkdir(parents=True, exist_ok=True)
    counts, reasons, cache, audit, examples = Counter(), Counter(), {}, [], []
    for path in trials:
        trial = read_json(path)
        outcome = {
            "trial": path.name,
            "phase": trial.get("phase"),
            "closure_feedback_passed": closure_passed(trial),
            "held_verified": trial.get("phase") == "held_verified" or trial.get("grasp_confirmed") is True,
            "grasp_quality_validated": trial.get("grasp_quality_validated") is True,
            "examples": 0,
        }
        audit.append(outcome)
        if not outcome["closure_feedback_passed"]:
            reasons["closure_feedback_not_confirmed"] += 1
            continue
        counts["closure_confirmed_trials"] += 1
        approach_path = reports / basename(trial.get("source"))
        if not approach_path.name.startswith("visual_approach_") or not approach_path.is_file():
            reasons["approach_report_missing"] += 1
            continue
        approach = read_json(approach_path)
        ids = {packet.get("capture", {}).get("target_id") for packet in approach.get("observations", [])}
        ids.add(trial.get("target_id"))
        ids.discard(None)
        if "acyclovir" in ids:
            ids.remove("acyclovir")
            ids.add("med_003")
        target = next(iter(ids)) if len(ids) == 1 else None
        if target not in TASKS:
            reasons["unknown_or_conflicting_target"] += 1
            continue
        outcome["target_id"] = target
        for before, after, intended, command in action_windows(approach, images, reasons):
            hashes = [checked_image(observation["image"], cache) for observation in (before, after)]
            if not all(hashes) or hashes[0] == hashes[1]:
                reasons["invalid_or_identical_jpegs"] += 1
                continue
            image_paths = []
            for observation, digest in zip((before, after), hashes):
                relative = Path("images") / f"{digest}.jpg"
                if not (output / relative).exists():
                    shutil.copyfile(observation["image"], output / relative)
                image_paths.append(relative.as_posix())
            examples.append({
                "episode": approach_path.stem,
                "trial": path.name,
                "day_utc": before["time"].date().isoformat(),
                "observed_at": before["time"].isoformat(),
                "next_observed_at": after["time"].isoformat(),
                "image": image_paths[0],
                "next_image": image_paths[1],
                "target_id": target,
                "instruction": TASKS[target],
                "planned_xyz_delta_cm": intended,
                "estimated_observed_xyz_delta_cm": [b - a for a, b in zip(before["tcp"], after["tcp"])],
                "commanded_joints": command.get("request", {}).get("targets", []),
                "start_joints": before["joints"],
                "end_joints": after["joints"],
                "closure_feedback_passed": True,
                "held_verified": outcome["held_verified"],
                "grasp_quality_validated": outcome["grasp_quality_validated"],
            })
            outcome["examples"] += 1

    day_by_episode = {}
    for row in examples:
        day_by_episode.setdefault(row["episode"], row["day_utc"])
    days = sorted(set(day_by_episode.values()))
    test_day = days[-1] if len(days) > 1 else None
    test_images = {row[key] for row in examples if day_by_episode[row["episode"]] == test_day
                   for key in ("image", "next_image")}
    blocked_episodes = {row["episode"] for row in examples if day_by_episode[row["episode"]] != test_day
                        and (row["image"] in test_images or row["next_image"] in test_images)}
    seen = set()
    with (output / "steps.jsonl").open("w", encoding="utf-8") as file:
        for row in examples:
            key = (row["episode"], row["image"], row["next_image"])
            if key in seen or row["episode"] in blocked_episodes:
                reasons["duplicate_or_cross_split_image"] += 1
                continue
            seen.add(key)
            row["split"] = "test" if day_by_episode[row["episode"]] == test_day else "train"
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[row["split"] + "_steps"] += 1
    summary = {"grasp_trial_reports": len(trials), **counts, "test_day_utc": test_day, "skipped": reasons}
    (output / "audit.json").write_text(json.dumps({"summary": summary, "trials": audit}, ensure_ascii=False,
                                                 indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
