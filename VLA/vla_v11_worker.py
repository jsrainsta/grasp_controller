"""GPU worker for V1.1 box proposals, hover and near/lift decisions."""
import argparse
import json
import os
from pathlib import Path
import sys

from PIL import Image
import numpy as np
from safetensors.torch import load_file

import train_first_frame_v11 as v11
import train_full_chain_v1 as v1
from replay_smolvla_local import load_predictor
from annotate_near_images import CONTEXT, encode_centerline
from export_demos import TASKS

from io import BytesIO


class Policy:
    def __init__(self, first, full, near, backbone):
        self.full = full
        self.near_path = near
        self.backbone = backbone
        self.near = None
        self.meta = v1.read(first / "evaluation.json")
        self.metrics = v1.read(full / "manifest.json")["metrics"]
        self.encoder = v1.Encoder(Path(self.meta["base"]), backbone)
        self.target = self.load(first, "target", 3, 5)
        self.hover = self.load(first, "hover", 13, 4)
        self.cache = {}

    def load(self, path, name, inputs, outputs):
        model = v11.Predictor(self.meta["channels"], inputs, outputs).cuda()
        model.load_state_dict(load_file(path / f"{name}.safetensors"))
        return model

    def process(self, req):
        stage = req["stage"]
        image = req["image"]
        if stage == "near_action":
            delta = self.near_action(image, req)
            return {"delta_mm": delta, "candidate": self.near[0]}
        for path in (image, req.get("previous")):
            if path and path not in self.cache:
                self.cache[path] = self.encoder.images([path])[0]
        if stage == "propose":
            rows = [{"image": image, "target": medicine} for medicine in v11.MEDICINES]
            confidence, boxes = v11.targets(self.target, v11.selection_input(rows, self.cache))
            return {"boxes": [{"profile_id": key, "box": box.tolist(), "score": float(score)}
                              for key, box, score in zip(v11.MEDICINES,
                                  boxes.cpu().numpy() * v11.SIZE, confidence.cpu())
                              if score >= self.meta["presence_threshold"]]}
        row = dict(req, previous=req.get("previous"))
        target = row["target"]
        if stage == "hover":
            inputs = v11.hover_input([row], self.cache, {image: np.array(req["box"]) / v11.SIZE})
            goal = v11.hover_eval(self.hover, inputs, [row], self.meta["hover_center"],
                                  self.meta["hover_scale"])[0]
            return {"goal": goal.tolist()}
        image_features, state = v1.features(row, self.cache)
        if stage == "near":
            decision = self.scores("fine_stage", image_features, state)
            stage_index = int(np.argmax(decision))
            if stage_index >= 2:
                return {"phase": v1.STAGES[stage_index], "delta_mm": None}
            return {"phase": v1.STAGES[stage_index], "delta_mm": self.near_action(image, req)}
        if stage == "verify":
            scores = self.scores("verify", image_features, state)
            return {"confirmed": bool(np.argmax(scores) == 1), "scores": scores.tolist()}
        if stage == "lift":
            return {"delta_mm": self.scores("lift", image_features, state).tolist()}
        raise ValueError(f"Unknown stage '{stage}'")

    def near_action(self, image, req):
        candidate, predict = self.load_near()
        task = TASKS[req["target"]]
        with Image.open(image) as photo:
            if candidate == "position_and_action":
                with Image.open(BytesIO(encode_centerline(photo))) as marked:
                    action = predict(marked, req["state"], f"Predict the next gripper movement. {CONTEXT} {task}.",
                                     req["index"])
            else:
                action = predict(photo, req["state"], task, req["index"])
        return action.tolist()

    def scores(self, name, image, state):
        return v1.infer_head(self.full, name, self.metrics[name]["vision_weight"], image[None], state[None])[0]

    def load_near(self):
        if self.near is None:
            candidate, predict, _ = load_predictor(self.near_path, self.backbone)
            self.near = candidate, predict
        return self.near


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("first", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    root = args.root
    model = Policy(args.first, root / "training/V1.0_20261210_refined",
                   root / "models/latest/smolvla-medarm", root / "models/smolvlm2-4cde9d2")
    print(json.dumps({"ready": "1.1"}), flush=True)
    for line in sys.stdin:
        try:
            answer = model.process(json.loads(line))
        except Exception as error:
            answer = {"error": str(error)}
        print(json.dumps(answer, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
