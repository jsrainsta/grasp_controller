"""Package additional paired acyclovir correction steps from historical reports."""
from collections import Counter
import json
import math
from zipfile import ZipFile, ZIP_DEFLATED

from export_demos import ROOT, TASKS, action_windows, checked_image, read_json


def main():
    camera = ROOT / "k210_camera"
    vla = ROOT / "VLA"
    reports = camera / "vision_grasp_results"
    original = [json.loads(line) for line in (vla / "data/steps.jsonl").read_text(encoding="utf-8").splitlines()]
    episodes = {row["episode"] for row in original}
    used = {row[key].split("/")[-1].split(".")[0] for row in original for key in ("image", "next_image")}
    images = {}
    for path in (camera / "vision_grasp_images").rglob("*.jpg"):
        images[path.name] = None if path.name in images else path
    rows, cache, counts = [], {}, Counter()
    output = vla / "runs/acyclovir_extra_corrections.zip"
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        added = set()
        for path in sorted(reports.glob("visual_approach_*.json")):
            if path.stem in episodes:
                continue
            report = read_json(path)
            ids = {o.get("capture", {}).get("target_id") for o in report["observations"]} - {None}
            if ids != {"med_003"} or report.get("seed_approach"):
                continue
            for before, after, plan, _ in action_windows(report, images, Counter()):
                actual = [b-a for a,b in zip(before["tcp"], after["tcp"])]
                # Only include observed motion in the intended direction with bounded discrepancy.
                if math.dist(plan, actual) > .75 or sum(a*b for a,b in zip(plan, actual)) <= 0:
                    continue
                digests = [checked_image(o["image"], cache) for o in (before, after)]
                if not all(digests) or any(d in used for d in digests) or digests[0] in added:
                    continue
                if before["time"].date().isoformat() >= "2026-12-04":
                    continue
                if not all(str(j) in before["joints"] for j in range(1,7)):
                    continue
                image = "images/" + digests[0] + ".jpg"
                archive.write(before["image"], image)
                rows.append({"episode":path.stem,"image":image,"instruction":TASKS["med_003"],
                             "state":[before["joints"][str(j)] for j in range(1,7)],"action_cm":plan,
                             "estimated_xyz_cm":actual,"next_image_sha256":digests[1],
                             "observed_at":before["time"].isoformat(),"approach_completed":report.get("completed") is True})
                counts[str(report.get("completed"))] += 1
                added.add(digests[0])
        archive.writestr("extra.jsonl", "".join(json.dumps(row)+"\n" for row in rows))
    print(output.name, output.stat().st_size, len(rows), len({row["episode"] for row in rows}), dict(counts))


if __name__ == "__main__":
    main()
