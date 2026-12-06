"""Export the K210 near-approach replay as separate LeRobot v3 Parquet datasets."""

import argparse
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq


CAMERA = "observation.images.k210"
STATE = "observation.state"
FPS = 1  # Logical step index only. Original timestamps remain in provenance.
SHARD = "chunk-000/file-000.parquet"
SCALARS = {
    "timestamp": "float32", "frame_index": "int64", "episode_index": "int64",
    "index": "int64", "task_index": "int64",
}
FEATURES = {
    CAMERA: {"dtype": "image", "shape": [480, 640, 3], "names": ["height", "width", "channels"]},
    STATE: {"dtype": "float32", "shape": [6], "names": [f"servo_{j}_units" for j in range(1, 7)]},
    "action": {"dtype": "float32", "shape": [3], "names": ["dx_cm", "dy_cm", "dz_cm"]},
    **{key: {"dtype": dtype, "shape": [1], "names": None} for key, dtype in SCALARS.items()},
}


def arrow_schema():
    hf = {CAMERA: {"_type": "Image"}}
    fields = {CAMERA: pa.struct([("bytes", pa.binary()), ("path", pa.string())])}
    for name in (STATE, "action"):
        width = FEATURES[name]["shape"][0]
        fields[name] = pa.list_(pa.float32(), width)
        hf[name] = {"feature": {"dtype": "float32", "_type": "Value"},
                    "length": width, "_type": "Sequence"}
    for name, dtype in SCALARS.items():
        fields[name] = pa.type_for_alias(dtype)
        hf[name] = {"dtype": dtype, "_type": "Value"}
    return pa.schema(list(fields.items()), metadata={
        b"huggingface": json.dumps({"info": {"features": hf}}).encode(),
    })


def read_image(source, name):
    path = source / name
    contents = path.read_bytes()
    with Image.open(BytesIO(contents)) as image:
        if image.format != "JPEG" or image.mode != "RGB" or image.size != (640, 480):
            raise ValueError(f"unexpected image format: {path}")
        pixels = np.array(image)
    if sha256(contents).hexdigest() != path.stem:
        raise ValueError(f"image hash mismatch: {path}")
    return {"bytes": contents, "path": path.name}, pixels


def stats(values, camera=False):
    values = np.asarray(values)
    count = len(values)
    if camera:
        values = values.reshape(-1, 3).astype(np.float32) / 255
    results = {
        "min": values.min(axis=0), "max": values.max(axis=0),
        "mean": values.mean(axis=0), "std": values.std(axis=0),
        **{f"q{percent:02}": result for percent, result in zip(
            (1, 10, 50, 90, 99), np.percentile(values, (1, 10, 50, 90, 99), axis=0))},
    }
    return {"count": [count], **{
        key: (value.reshape(3, 1, 1) if camera else np.atleast_1d(value)).tolist()
        for key, value in results.items()
    }}


def describe(frames, pixels):
    return {
        key: stats(pixels if key == CAMERA else [frame[key] for frame in frames], key == CAMERA)
        for key in FEATURES
    }


def save_table(root, name, table):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def write_split(source, root, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["episode"]].append(row)
    tasks = sorted({row["instruction"] for row in rows})
    frames, pixels, episodes, provenance = [], [], [], []
    for episode_index, (episode, sequence) in enumerate(sorted(groups.items())):
        sequence.sort(key=lambda row: datetime.fromisoformat(row["observed_at"]))
        start = len(frames)
        for i, row in enumerate(sequence):
            if i and sequence[i - 1]["next_image"] != row["image"]:
                raise ValueError(f"discontinuous episode: {episode}")
            if not row["closure_feedback_passed"]:
                raise ValueError(f"missing closure evidence: {episode}")
            image, array = read_image(source, row["image"])
            state = [row["start_joints"][str(j)] for j in range(1, 7)]
            action = row["planned_xyz_delta_cm"]
            if len(action) != 3 or not np.isfinite(state + action).all():
                raise ValueError(f"invalid state or action: {episode}")
            frames.append({
                CAMERA: image, STATE: state, "action": action, "timestamp": i / FPS,
                "frame_index": i, "episode_index": episode_index,
                "index": len(frames), "task_index": tasks.index(row["instruction"]),
            })
            pixels.append(array)
            provenance.append({"index": len(frames) - 1, "episode_index": episode_index, **row})
        episode_stats = describe(frames[start:], pixels[start:])
        episodes.append({
            "episode_index": episode_index, "length": len(sequence),
            "tasks": sorted({row["instruction"] for row in sequence}),
            "dataset_from_index": start, "dataset_to_index": len(frames),
            "data/chunk_index": 0, "data/file_index": 0,
            "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0,
            **{f"stats/{key}/{metric}": value for key, entries in episode_stats.items()
               for metric, value in entries.items()},
        })
    save_table(root, f"data/{SHARD}", pa.Table.from_pylist(frames, schema=arrow_schema()))
    save_table(root, f"meta/episodes/{SHARD}", pa.Table.from_pylist(episodes))
    task_table = pa.Table.from_pandas(pd.DataFrame(
        {"task_index": range(len(tasks))}, index=pd.Index(tasks, name="task")
    ))
    save_table(root, "meta/tasks.parquet", task_table)
    info = {
        "codebase_version": "v3.0", "robot_type": "medicine_cart",
        "fps": FPS, "total_episodes": len(episodes), "total_frames": len(frames),
        "total_tasks": len(tasks), "chunks_size": 1000,
        "data_files_size_in_mb": 100, "video_files_size_in_mb": 200,
        "splits": {"train": f"0:{len(episodes)}"}, "features": FEATURES,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": None,
    }
    for name, data in (("info", info), ("stats", describe(frames, pixels))):
        (root / f"meta/{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (root / "provenance.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in provenance), encoding="utf-8")
    return {"episodes": len(episodes), "frames": len(frames)}


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=here / "data")
    parser.add_argument("--output", type=Path, default=here / "runs/lerobot_acyclovir")
    parser.add_argument("--target", default="med_003")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a fresh directory")
    rows = [json.loads(line) for line in (args.source / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    splits = {split: [row for row in rows if row["target_id"] == args.target and row["split"] == split]
              for split in ("train", "test")}
    if not all(splits.values()):
        parser.error("selected target must have both training and held-out rows")
    train, test = splits.values()
    if ({row["episode"] for row in train} & {row["episode"] for row in test}
            or {row[key] for row in train for key in ("image", "next_image")}
            & {row[key] for row in test for key in ("image", "next_image")}):
        parser.error("training and held-out rows overlap")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        bundle = Path(temp) / "dataset"
        summary = {split: write_split(args.source, bundle / split, group) for split, group in splits.items()}
        bundle.rename(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
