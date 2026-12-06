"""Score the held-out day offline; optionally compare a running OpenVLA API."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--url")
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    if args.url:
        from predict_remote import predict
    with (args.data / "steps.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    train = [row for row in rows if row["target_id"] == "med_003" and row["split"] == "train"]
    test = [row for row in rows if row["target_id"] == "med_003" and row["split"] == "test"]
    if not train or not test:
        parser.error("acyclovir train and test rows are both required")
    baseline = [median(values) for values in zip(*(row["planned_xyz_delta_cm"] for row in train))]
    entries = []
    for row in test:
        plan = row["planned_xyz_delta_cm"]
        result = {
            "image": row["image"],
            "planned_xyz_cm": plan,
            "observed_xyz_estimate_cm": row["estimated_observed_xyz_delta_cm"],
            "baseline_error_mm": math.dist(baseline, plan) * 10,
        }
        if args.url:
            reply = predict(args.url, args.data / row["image"], row["instruction"],
                            "medicine_near_demo", args.timeout)
            xyz = reply["action"][:3]
            result.update(reply, model_error_mm=math.dist(xyz, plan) * 10,
                          model_z_same_direction=xyz[2] * plan[2] > 0)
        entries.append(result)
    summary = {
        "test_episodes": len({row["episode"] for row in test}),
        "steps": len(test),
        "baseline_train_median_xyz_cm": baseline,
        "baseline_mean_error_mm": mean(row["baseline_error_mm"] for row in entries),
    }
    if args.url:
        summary["model_mean_error_mm"] = mean(row["model_error_mm"] for row in entries)
        summary["model_z_direction_agreements"] = sum(row["model_z_same_direction"] for row in entries)
        summary["median_request_seconds"] = median(row["request_seconds"] for row in entries)
    print(json.dumps({"summary": summary, "steps": entries}, indent=2))


if __name__ == "__main__":
    main()
