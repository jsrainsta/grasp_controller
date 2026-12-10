"""Cloud-only training entry embedded in SmolVLA_Colab_Staged.ipynb."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from safetensors.torch import load_file, save_file
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


CAM = "observation.images.k210"
STATE = "observation.state"
SPLITS = ("train", "val", "test")
STAGES = ("align_horizontally", "descend_small_step", "ready_for_closure_check",
          "observation_unreliable")
SCALE = np.array([100, 100, 50], dtype=np.float32)


def load_data():
    groups = {split: [] for split in SPLITS}
    episodes, images = {}, {}
    with ZipFile("smolvla_stage_corrections_20261209.zip") as archive:
        for line in archive.read("annotations.jsonl").splitlines():
            row = json.loads(line)
            split = row["split"]
            if split not in groups:
                raise ValueError(f"Unknown split {split}")
            assert episodes.setdefault(row["episode"], split) == split
            for key in ("source_sha256", "next_image_sha256"):
                if key in row:
                    assert images.setdefault(row[key], split) == split
            if not row.get("state") or not row.get("instruction"):
                continue
            image_bytes = archive.read(row["image"])
            assert sha256(image_bytes).hexdigest() == row["annotated_sha256"]
            with Image.open(BytesIO(image_bytes)) as image:
                assert image.mode == "RGB" and image.size == (640, 480)
                row["pixels"] = torch.from_numpy(np.array(image)).permute(2, 0, 1)
            row["state"] = torch.tensor(row["state"], dtype=torch.float32)
            assert row["state"].shape == (6,) and torch.isfinite(row["state"]).all()
            if row.get("stage_action_mm") is not None:
                row["action"] = torch.tensor(row["stage_action_mm"], dtype=torch.float32) / 10
                assert row["action"].shape == (3,) and torch.isfinite(row["action"]).all()
            labels = row.get("labels") or {}
            if labels.get("box_top_center_in_frame"):
                row["position"] = torch.tensor(
                    [*labels["box_top_center_offset_from_image_center_px"], labels["tcp_height_above_board_mm"]],
                    dtype=torch.float32
                ) / torch.from_numpy(SCALE)
                assert torch.isfinite(row["position"]).all()
            groups[split].append(row)
    return groups


def statistics(values):
    data = torch.stack(values)
    return {"mean": data.mean(0), "std": data.std(0, unbiased=False).clamp_min(1e-5)}


def make_batch(row, pre, training=False):
    batch = {CAM: row["pixels"][None].float().div_(255), STATE: row["state"][None],
             "task": [f"Predict the next gripper movement. {row['robot_context']} {row['instruction']}."]}
    if training:
        batch["action"] = row["action"][None, None]
    return pre(batch)


def observation_features(policy, batch):
    images, masks = policy.prepare_images(batch)
    prefix, valid, _ = policy.model.embed_prefix(
        images, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
        state=policy.prepare_state(batch),
    )
    valid = valid[..., None]
    return (prefix.float() * valid).sum(1) / valid.sum(1).clamp_min(1)


def make_heads(width):
    return nn.ModuleDict({
        "stage": nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, len(STAGES))),
        "position": nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 3)),
    }).cuda()


def sample(rows, key, rng):
    counts = Counter(row[key] for row in rows)
    weights = torch.tensor([1 / counts[row[key]] for row in rows])
    while True:
        for index in torch.multinomial(weights, len(rows), replacement=True, generator=rng).tolist():
            yield rows[index]


@torch.inference_mode()
def score(policy, heads, pre, post, rows):
    policy.eval()
    heads.eval()
    stages = {stage: {"total": 0, "correct": 0, "predicted_drop_over_2_mm": 0} for stage in STAGES}
    motion, positions = [], []
    with torch.random.fork_rng(devices=[0]):
        for index, row in enumerate(rows):
            stage = row.get("stage_label")
            batch = make_batch(row, pre)
            if stage in STAGES or "position" in row:
                features = observation_features(policy, batch)
                if stage in STAGES:
                    stats = stages[stage]
                    stats["total"] += 1
                    stats["correct"] += int(heads["stage"](features).argmax(1).item() == STAGES.index(stage))
                if "position" in row:
                    estimate = heads["position"](features)[0].cpu().numpy()
                    positions.append(np.abs(estimate - row["position"].numpy()) * SCALE)
            if "action" in row:
                torch.manual_seed(4242 + index)
                policy.reset()
                pred = post(policy.select_action(batch)).cpu().numpy().reshape(3) * 10
                ref = row["action"].numpy() * 10
                assert np.isfinite(pred).all()
                if stage in STAGES:
                    stages[stage]["predicted_drop_over_2_mm"] += int(pred[2] < -2)
                motion.append({"image": row["image"], "episode": row["episode"], "stage": stage,
                               "reference_mm": ref.tolist(), "predicted_mm": pred.tolist(),
                               "error_mm": float(np.linalg.norm(pred - ref))})
    by_stage = {stage: [r["error_mm"] for r in motion if r["stage"] == stage]
                for stage in STAGES[:2]}
    assert all(by_stage.values()) and positions
    return {"stage": stages, "position_samples": len(positions),
            "position_mae_px_px_mm": np.mean(positions, axis=0).tolist(),
            "action_samples": len(motion), "action_mae_mm": float(np.mean([r["error_mm"] for r in motion])),
            "action_error_by_stage_mm": {key: float(np.mean(values)) for key, values in by_stage.items()},
            "action_balanced_error_mm": float(np.mean([np.mean(values) for values in by_stage.values()])),
            "rows": motion}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--max-seconds", type=int, default=2400)
    args = parser.parse_args()
    if args.steps < 1 or args.max_seconds < 1:
        parser.error("steps and max-seconds must be positive")
    out = args.output
    out.mkdir()
    groups = load_data()
    train = groups["train"]
    actions = [r for r in train if "action" in r]
    stage_rows = [r for r in train if r.get("stage_label") in STAGES]
    position_rows = [r for r in train if "position" in r]
    for split, rows in groups.items():
        print(split, len(rows), Counter(r.get("stage_label") for r in rows),
              "actions", sum("action" in r for r in rows), "positions", sum("position" in r for r in rows),
              flush=True)
    stats = {STATE: statistics([r["state"] for r in train]),
             "action": statistics([r["action"] for r in actions])}
    base, backbone = Path("model_paths.txt").read_text().splitlines()
    torch.manual_seed(42)
    config = PreTrainedConfig.from_pretrained(base, local_files_only=True)
    source_metadata = Path(base) / "selected.json"
    initialization = json.loads(source_metadata.read_text(encoding="utf-8")) if source_metadata.is_file() else {}
    config.device = "cpu"
    config.n_action_steps = config.chunk_size = 1
    config.input_features = {CAM: PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
                             STATE: PolicyFeature(FeatureType.STATE, (6,))}
    config.output_features = {"action": PolicyFeature(FeatureType.ACTION, (3,))}
    config.push_to_hub = False
    repo = config.vlm_model_name
    config.vlm_model_name = backbone
    policy = SmolVLAPolicy.from_pretrained(base, config=config, local_files_only=True).float().cuda()
    config.device = "cuda"
    pre, post = make_smolvla_pre_post_processors(config, stats)
    config.vlm_model_name = repo
    heads = make_heads(policy.model.state_proj.out_features)
    rng = torch.Generator().manual_seed(42)
    for row in position_rows:
        row["side"] = row["labels"]["box_side"]
    action_examples = sample(actions, "stage_label", rng)
    stage_examples = sample(stage_rows, "stage_label", rng)
    position_examples = sample(position_rows, "side", rng)
    params = [p for p in [*policy.parameters(), *heads.parameters()] if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-5)
    history, best = [], float("inf")
    started = monotonic()
    for step in range(args.steps + 1):
        if monotonic() - started > args.max_seconds:
            raise TimeoutError(f"Training exceeded {args.max_seconds}s")
        if step in (0, 100, 250, args.steps):
            metrics = score(policy, heads, pre, post, groups["val"])
            metrics.pop("rows")
            history.append({"step": step, **metrics})
            (out / "validation.json").write_text(json.dumps(history, indent=2))
            print(history[-1], "peak MiB", round(torch.cuda.max_memory_allocated() / 2**20), flush=True)
            if step and metrics["action_balanced_error_mm"] < best:
                best = metrics["action_balanced_error_mm"]
                config.load_vlm_weights = False
                policy.save_pretrained(out)
                pre.save_pretrained(out, config_filename="policy_preprocessor.json")
                post.save_pretrained(out, config_filename="policy_postprocessor.json")
                save_file({k: v.detach().cpu() for k, v in heads.state_dict().items()}, out / "auxiliary.safetensors")
                selected = {"candidate": "staged", "step": step, "stages": STAGES,
                            "position_scale": SCALE.tolist(), "action_units": "cm",
                            "base_revision": initialization.get("base_revision", Path(base).name),
                            "backbone_revision": initialization.get("backbone_revision", Path(backbone).name),
                            "initialization": initialization, "training_steps": args.steps}
                (out / "selected.json").write_text(json.dumps(selected, indent=2))
        if step == args.steps:
            break
        policy.train()
        heads.train()
        optimizer.zero_grad(set_to_none=True)
        action_loss, _ = policy(make_batch(next(action_examples), pre, training=True))
        assert torch.isfinite(action_loss)
        action_loss.backward()
        row = next(stage_examples)
        features = observation_features(policy, make_batch(row, pre))
        label = torch.tensor([STAGES.index(row["stage_label"])], device="cuda")
        stage_loss = nn.functional.cross_entropy(heads["stage"](features), label)
        (0.25 * stage_loss).backward()
        row = next(position_examples)
        features = observation_features(policy, make_batch(row, pre))
        position_loss = nn.functional.smooth_l1_loss(heads["position"](features), row["position"][None].cuda())
        (0.5 * position_loss).backward()
        torch.nn.utils.clip_grad_norm_(params, 10, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 50 == 0:
            print("step", step + 1, "loss", [float(x.detach()) for x in (action_loss, stage_loss, position_loss)], flush=True)
    del optimizer, params, policy, heads
    torch.cuda.empty_cache()
    config = PreTrainedConfig.from_pretrained(out, local_files_only=True)
    config.vlm_model_name = backbone
    config.device = "cpu"
    policy = SmolVLAPolicy.from_pretrained(out, config=config, local_files_only=True, strict=True).float().cuda()
    config.device = "cuda"
    pre, post = make_pre_post_processors(policy_cfg=config, pretrained_path=str(out),
        preprocessor_overrides={"device_processor": {"device": "cuda"},
                                "tokenizer_processor": {"tokenizer_name": backbone}})
    heads = make_heads(policy.model.state_proj.out_features)
    heads.load_state_dict(load_file(out / "auxiliary.safetensors"))
    result = score(policy, heads, pre, post, groups["test"])
    (out / "offline_summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
