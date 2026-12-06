"""Build an acyclovir XYZ-only OpenVLA smoke dataset on the GPU host (CPU conversion)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds


DATASET = "medicine_near_demo"


class MedicineNearDemo(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version("1.0.0")
    SOURCE = None

    def _info(self):
        return self.dataset_info_from_configs(features=tfds.features.FeaturesDict({
            "episode_metadata": {"episode_id": tfds.features.Text()},
            "steps": tfds.features.Dataset({
                "observation": {"image": tfds.features.Image(shape=(480, 640, 3), encoding_format="jpeg")},
                "action": tfds.features.Tensor(shape=(7,), dtype=np.float32),
                "language_instruction": tfds.features.Text(),
                "is_first": tfds.features.Scalar(dtype=np.bool_),
                "is_last": tfds.features.Scalar(dtype=np.bool_),
                "is_terminal": tfds.features.Scalar(dtype=np.bool_),
            }),
        }))

    def _split_generators(self, dl_manager):
        episodes = defaultdict(list)
        with (self.SOURCE / "steps.jsonl").open(encoding="utf-8") as manifest:
            for line in manifest:
                row = json.loads(line)
                if row["split"] == "train" and row["target_id"] == "med_003":
                    episodes[row["episode"]].append(row)
        if not episodes:
            raise ValueError("no acyclovir training episodes")
        return {"train": self._generate_examples(episodes)}

    def _generate_examples(self, episodes):
        for episode, rows in sorted(episodes.items()):
            rows.sort(key=lambda row: row["observed_at"])
            steps = []
            for index, row in enumerate(rows):
                # A gap must not be presented as a contiguous robot trajectory.
                if index and row["image"] != rows[index - 1]["next_image"]:
                    raise ValueError(f"discontinuous trajectory: {episode}")
                action = [*row["planned_xyz_delta_cm"], 0, 0, 0, 1]
                steps.append({
                    "observation": {"image": str(self.SOURCE / row["image"])},
                    "action": np.asarray(action, dtype=np.float32),
                    "language_instruction": row["instruction"],
                    "is_first": index == 0,
                    "is_last": False,
                    "is_terminal": False,
                })
            steps.append({
                "observation": {"image": str(self.SOURCE / rows[-1]["next_image"])},
                "action": np.zeros(7, dtype=np.float32),
                "language_instruction": rows[-1]["instruction"],
                "is_first": False,
                "is_last": True,
                "is_terminal": False,
            })
            yield episode, {"episode_metadata": {"episode_id": episode}, "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    MedicineNearDemo.SOURCE = args.source.resolve()
    builder = MedicineNearDemo(data_dir=str(args.output))
    if (args.output / DATASET / str(builder.version) / "dataset_info.json").exists():
        parser.error("dataset already exists; choose a new output directory for a fresh build")
    builder.download_and_prepare()
    print(builder.info.splits)


if __name__ == "__main__":
    main()
