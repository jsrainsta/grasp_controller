"""Export centerline images and separate geometry labels from saved grasp logs."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from export_demos import ROOT, TASKS, basename, read_json


CAMERA = ROOT / "k210_camera"
RUNS = ROOT / "VLA/runs"
INTRINSICS = CAMERA / "camera_calibration_results/diagnostic_20261026_58dc9618/intrinsics_candidate.json"
CONTEXT = "The vertical green line marks the centerline between the two gripper pads."


def geometry(visual, matrix, distortion):
    camera_object = np.asarray(visual.get("T_camera_object"), dtype=float)
    board_object = np.asarray(visual.get("T_board_object"), dtype=float)
    tcp_board = np.asarray(visual.get("tcp_board_cm"), dtype=float)
    if (camera_object.shape, board_object.shape, tcp_board.shape) != ((4, 4), (4, 4), (3,)):
        return None
    center = camera_object[:3, 3]
    if not all(np.isfinite(value).all() for value in (center, board_object, tcp_board)) or center[2] <= 0:
        return None
    pixel = cv2.projectPoints(center.reshape(1, 3), np.zeros(3), np.zeros(3), matrix, distortion)[0].reshape(2)
    if not np.isfinite(pixel).all():
        return None
    offset = float(pixel[0] - 320)
    in_frame = bool(0 <= pixel[0] < 640 and 0 <= pixel[1] < 480)
    return {
        "box_top_center_px": pixel.tolist(),
        "box_top_center_in_frame": in_frame,
        "box_top_center_offset_from_image_center_px": [offset, float(pixel[1] - 240)],
        "box_side": ("left" if offset < -4 else "right" if offset > 4 else "center") if in_frame else None,
        "box_top_center_camera_mm": (center * 10).tolist(),
        "box_top_center_minus_tcp_board_mm": ((board_object[:3, 3] - tcp_board) * 10).tolist(),
        "tcp_height_above_board_mm": float(-tcp_board[2] * 10),
        "box_top_height_above_board_mm": float(-board_object[2, 3] * 10),
        "board_fit_rmse_px": visual.get("board_rmse_px"),
        "object_fit_rmse_px": visual.get("object_rmse_px"),
    }


def encode_centerline(image):
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for y in range(0, canvas.height, 24):
        draw.line((320, y, 320, min(y + 13, canvas.height - 1)), fill=(28, 255, 84), width=3)
    result = BytesIO()
    canvas.save(result, format="JPEG", quality=78, optimize=True)
    return result.getvalue()


def main():
    intrinsic = read_json(INTRINSICS)
    matrix = np.asarray(intrinsic["camera_matrix_px"], dtype=float)
    distortion = np.asarray(intrinsic["distortion_coefficients"], dtype=float)
    with ZipFile(RUNS / "smolvla_lateral_corrections.zip") as archive:
        actions = {r["image_sha256"]: r for r in map(json.loads, archive.read("samples.jsonl").splitlines())}
    episode_split = {r["episode"]: r["split"] for r in actions.values()}
    episode_target = {r["episode"]: r["target"] for r in actions.values()}
    ownership = {r[key]: r["split"] for r in actions.values()
                 for key in ("image_sha256", "next_image_sha256")}
    paths = defaultdict(list)
    for path in (CAMERA / "vision_grasp_images").rglob("*.jpg"):
        paths[path.name].append(path)

    rows, encoded, seen, omitted = [], {}, set(), Counter()
    for report_path in sorted((CAMERA / "vision_grasp_results").glob("visual_approach_*.json")):
        report = read_json(report_path)
        if report.get("seed_approach"):
            continue
        episode = report_path.stem
        for index, packet in enumerate(report.get("observations", [])):
            visual = packet.get("visual", {})
            name = basename(visual.get("image") or packet.get("capture", {}).get("image_path"))
            if packet.get("integrity", {}).get("valid") is not True or len(paths[name]) != 1:
                omitted["missing_unique_reliable_image"] += 1
                continue
            path = paths[name][0]
            raw = path.read_bytes()
            digest = sha256(raw).hexdigest()
            prior = actions.get(digest)
            if prior and (episode != prior["episode"]
                          or packet.get("after", {}).get("received_at") != prior["observed_at"]):
                continue
            split = episode_split.get(episode, "review")
            if digest in seen or ownership.get(digest, split) != split:
                omitted["duplicate_or_conflicting_split"] += 1
                continue
            label = geometry(visual, matrix, distortion)
            if label is None:
                omitted["no_projectable_geometry"] += 1
                continue
            try:
                with Image.open(BytesIO(raw)) as image:
                    if image.size != (640, 480) or image.format != "JPEG":
                        omitted["unexpected_image_format"] += 1
                        continue
                    data = encode_centerline(image)
            except OSError:
                omitted["image_decode_error"] += 1
                continue
            filename = f"images/{digest}.jpg"
            target = prior["target"] if prior else packet.get("capture", {}).get("target_id")
            target = target or episode_target.get(episode)
            target = "med_003" if target == "acyclovir" else target
            joints = packet.get("after", {}).get("joint_median", {})
            state = [joints.get(str(j)) for j in range(1, 7)]
            row = dict(image=filename, source_image=str(path.relative_to(ROOT).as_posix()),
                       source_sha256=digest, annotated_sha256=sha256(data).hexdigest(),
                       source_report=str(report_path.relative_to(ROOT).as_posix()),
                       observation_index=index, episode=episode, split=split,
                       target=target, instruction=TASKS.get(target), robot_context=CONTEXT,
                       centerline_x_px=320, labels=label)
            if all(isinstance(x, (int, float)) and np.isfinite(x) for x in state):
                row["state"] = state
            if prior:
                row.update(state=prior["state"], action_mm=[x * 10 for x in prior["action_cm"]],
                           quality=prior["quality"], next_image_sha256=prior["next_image_sha256"])
            encoded[filename] = data
            rows.append(row)
            seen.add(digest)

    if not actions.keys() <= seen:
        raise ValueError(f"Geometry was missing for {len(actions.keys() - seen)} audited action samples")
    counts = {}
    for split in ("train", "val", "test", "review"):
        part = [r for r in rows if r["split"] == split]
        counts[split] = dict(images=len(part), actions=sum("action_mm" in r for r in part),
                             sides=dict(Counter(r["labels"]["box_side"] or "out_of_frame" for r in part)))
    summary = dict(counts=counts, omitted=dict(omitted), image_context=CONTEXT,
                   geometry_source="saved calibrated geometry estimates, not independent measurements")
    output = RUNS / "smolvla_annotated_near_images.zip"
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, data in encoded.items():
            archive.writestr(name, data)
        archive.writestr("annotations.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
        archive.writestr("summary.json", json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(output.name, output.stat().st_size)


if __name__ == "__main__":
    main()
