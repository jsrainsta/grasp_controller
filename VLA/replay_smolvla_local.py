"""Replay a project SmolVLA checkpoint on saved near-camera images."""
import argparse
from io import BytesIO
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile


def load_predictor(model, backbone):
    for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (model / name).is_file():
            raise FileNotFoundError(model / name)
    selected = json.loads((model / "selected.json").read_text(encoding="utf-8"))
    candidate = selected["candidate"]
    if candidate not in {"position_and_action", "natural_sampling", "more_lateral_sampling"}:
        raise ValueError(f"Unsupported checkpoint: {candidate}")
    annotated = candidate == "position_and_action"
    for name in ("config.json", "tokenizer.json", "preprocessor_config.json"):
        if not (backbone / name).is_file():
            raise FileNotFoundError(backbone / name)
    os.environ["HF_HUB_OFFLINE"] = "1"

    import numpy as np
    from PIL import Image
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    config = PreTrainedConfig.from_pretrained(model, local_files_only=True)
    config.vlm_model_name = str(backbone)
    config.device = "cpu"
    policy = SmolVLAPolicy.from_pretrained(model, config=config, local_files_only=True, strict=True)
    policy = policy.float().cuda().eval()
    config.device = "cuda"
    pre, post = make_pre_post_processors(
        policy_cfg=config, pretrained_path=str(model),
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "tokenizer_processor": {"tokenizer_name": str(backbone)},
        },
    )
    torch.cuda.reset_peak_memory_stats()

    @torch.inference_mode()
    def predict(image, state, task, index):
        if image.size != (640, 480):
            raise ValueError(f"Expected 640×480 near image, got {image.size}")
        rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
        batch = {"observation.images.k210": rgb[None].float().div_(255),
                 "observation.state": torch.tensor([state], dtype=torch.float32),
                 "task": [task]}
        torch.manual_seed(4242 + index)
        policy.reset()
        prediction = post(policy.select_action(pre(batch))).cpu().numpy().reshape(-1) * 10
        if prediction.shape != (3,) or not np.isfinite(prediction).all():
            raise RuntimeError("Model returned an invalid XYZ movement")
        return prediction

    return candidate, predict, lambda: torch.cuda.max_memory_allocated() / 2**20


def serve(candidate, predict):
    from PIL import Image
    from annotate_near_images import CONTEXT, encode_centerline
    from export_demos import TASKS

    print(json.dumps({"ready": candidate}), flush=True)
    for index, line in enumerate(sys.stdin):
        try:
            request = json.loads(line)
            task = TASKS[request["target"]]
            with Image.open(request["image"]) as source:
                if candidate == "position_and_action":
                    task = f"Predict the next gripper movement. {CONTEXT} {task}."
                    with Image.open(BytesIO(encode_centerline(source))) as marked:
                        action = predict(marked, request["state"], task, index)
                else:
                    action = predict(source, request["state"], task, index)
            result = {"delta_mm": action.tolist()}
        except Exception as error:
            result = {"error": str(error)}
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--backbone", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=18)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    candidate, predict, peak = load_predictor(args.model.resolve(), args.backbone.resolve())
    if args.worker:
        serve(candidate, predict)
        return
    import numpy as np
    from PIL import Image

    annotated = candidate == "position_and_action"
    dataset = "smolvla_annotated_near_images.zip" if annotated else "smolvla_lateral_corrections.zip"
    results = []
    with ZipFile(Path(__file__).resolve().parent / "runs" / dataset) as archive:
        manifest = "annotations.jsonl" if annotated else "samples.jsonl"
        rows = [json.loads(line) for line in archive.read(manifest).splitlines()]
        rows = [row for row in rows if row["split"] == "test" and (not annotated or "action_mm" in row)]
        for index, row in enumerate(rows[:args.limit]):
            if annotated:
                image_name = row["image"]
                task = f"Predict the next gripper movement. {row['robot_context']} {row['instruction']}."
                reference = np.asarray(row["action_mm"])
            else:
                image_name = f"images/{row['image_sha256']}.jpg"
                task = row["task"]
                reference = np.asarray(row["action_cm"]) * 10
            start = perf_counter()
            with Image.open(BytesIO(archive.read(image_name))) as image:
                prediction = predict(image, row["state"], task, index)
            result = {"episode": row["episode"], "reference_mm": reference.tolist(),
                      "predicted_mm": prediction.tolist(),
                      "error_mm": float(np.linalg.norm(prediction - reference)),
                      "seconds": perf_counter() - start}
            results.append(result)
            print(json.dumps(result), flush=True)
    if not results:
        raise RuntimeError("No test observations found")
    print(json.dumps({"candidate": candidate, "samples": len(results),
                      "mean_error_mm": float(np.mean([r["error_mm"] for r in results])),
                      "peak_cuda_allocated_MiB": peak()}, indent=2))


if __name__ == "__main__":
    main()
