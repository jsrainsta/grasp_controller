"""Train a near-camera model from RGB and joint feedback. Geometry is a training label."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

import train_full_chain_v1 as v1


class NearModel(nn.Module):
    def __init__(self, channels, extra):
        super().__init__()
        self.vision = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 32), nn.GELU())
        self.shared = nn.Sequential(nn.Linear(16 * 32 + extra, 96), nn.LayerNorm(96),
                                    nn.GELU(), nn.Dropout(.15))
        self.geometry = nn.Linear(96, 4)
        self.output = nn.Linear(100, 10)

    def forward(self, rgb, state):
        embedding = self.shared(torch.cat((self.vision(rgb).flatten(1), state), 1))
        geometry = self.geometry(embedding)
        output = self.output(torch.cat((embedding, geometry), 1))
        return output[:, :4], output[:, 4:].reshape(-1, 2, 3), geometry


def load_rows(directory):
    with ZipFile(v1.NEAR) as archive:
        labels = {row["source_sha256"]: row.get("labels") for line in archive.read("annotations.jsonl").splitlines()
                  if (row := json.loads(line)).get("source_sha256")}
    rows = v1.read(directory / "dataset_manifest.json")
    action = {row["image"]: row["label"] for row in rows if row["task"] == "fine_xyz"}
    result = []
    for row in rows:
        if row["task"] != "fine_stage":
            continue
        digest = v1.fingerprint(Path(row["image"]))
        geometry = labels.get(digest)
        answer = None
        if geometry:
            answer = [*geometry["box_top_center_minus_tcp_board_mm"],
                      geometry["tcp_height_above_board_mm"]]
        result.append({**row, "action": action.get(row["image"]), "geometry": answer})
    return result


def tensors(rows, cache, device):
    images, states = map(np.stack, zip(*(v1.features(row, cache) for row in rows)))
    def tensor(data, dtype=torch.float32):
        return torch.as_tensor(np.asarray(data), dtype=dtype, device=device)
    return (tensor(images.reshape(len(rows), -1, 16).transpose(0, 2, 1)), tensor(states),
            tensor([r["label"] for r in rows], torch.long),
            tensor([r["action"] or [np.nan] * 3 for r in rows]) / 5,
            tensor([r["geometry"] or [np.nan] * 4 for r in rows]) / 30)


@torch.inference_mode()
def assess(model, data):
    model.eval()
    images, state, labels, reference, geo = data
    stage_scores, actions, geom = model(images, state)
    stage = stage_scores.argmax(1)
    move = 5 * actions[torch.arange(len(stage), device=stage.device), stage.clamp_max(1)]
    move[stage == 0, 2] = 0
    stops = stage >= 2
    horizontal = labels == 0
    valid = torch.isfinite(reference).all(1)
    effective = move.masked_fill(stops[:, None], 0)
    error = torch.linalg.vector_norm(effective - 5 * reference, dim=1)
    confusion = [[int(((labels == i) & (stage == j)).sum()) for j in range(4)] for i in range(4)]
    geometry_valid = torch.isfinite(geo).all(1)
    mean_geometry = (30 * (geom[geometry_valid] - geo[geometry_valid]).abs().mean(0)).tolist()
    numbers = {"confusion": confusion, "stage_correct": int((labels == stage).sum()),
               "horizontal": int(horizontal.sum()),
               "horizontal_descents": int((horizontal & ~stops & (move[:, 2] < -2)).sum()),
               "action_count": int(valid.sum()), "premature_no_move": int((valid & stops).sum()),
               "premature_closure": int((valid & (stage == 2)).sum()),
               "mean_effective_error_mm": float(error[valid].mean()),
               "mean_geometry_error_mm": mean_geometry}
    return numbers, stage.cpu().tolist(), [None if stop else m for stop, m in zip(stops.tolist(), move.tolist())]


def fit(train, validation, *, auxiliary, seed):
    torch.manual_seed(seed)
    images, state, stage, action, geo = train
    model = NearModel(images.shape[-1], state.shape[-1]).to(images.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.02)
    count = stage.bincount(minlength=4).clamp_min(1)
    weights = count.float().rsqrt()
    gmask = torch.isfinite(geo).all(1)
    amask = torch.isfinite(action).all(1)
    best = None
    history = []
    for epoch in range(1, 81):
        model.train()
        for indices in torch.randperm(len(stage), device=stage.device).split(32):
            score, move, geometry = model(images[indices], state[indices])
            labels = stage[indices]
            loss = nn.functional.cross_entropy(score, labels, weight=weights)
            selected = amask[indices]
            if selected.any():
                loss += nn.functional.smooth_l1_loss(
                    move[selected, labels[selected]], action[indices[selected]])
            selected = gmask[indices]
            if auxiliary and selected.any():
                loss += nn.functional.smooth_l1_loss(geometry[selected], geo[indices[selected]])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0:
            result, _, _ = assess(model, validation)
            history.append({"epoch": epoch, **result})
            criteria = (result["mean_effective_error_mm"] + 2 * result["horizontal_descents"]
                        + 1.5 * result["premature_closure"] + .4 * result["premature_no_move"])
            if best is None or criteria < best[0]:
                best = (criteria, epoch, {k: value.detach().cpu().clone()
                                         for k, value in model.state_dict().items()})
    model.load_state_dict(best[2])
    return model, best[:2], history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    manifest = v1.read(args.checkpoint / "manifest.json")
    rows = load_rows(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    encoder = v1.Encoder(Path(manifest["base"]), Path(manifest["backbone"]))
    cache = {}
    paths = list(dict.fromkeys(row["image"] for row in rows))
    for start in range(0, len(paths), 8):
        batch = paths[start:start + 8]
        cache.update(zip(batch, encoder.images(batch)))
    splits = {split: [r for r in rows if r["split"] == split] for split in ("train", "val", "test")}
    train, validation, test = (tensors(subset, cache, "cuda") for subset in splits.values())
    runs = {}
    states = {}
    for auxiliary in (False, True):
        name = "training_geometry" if auxiliary else "action_and_stage"
        model, (score, epoch), history = fit(train, validation, auxiliary=auxiliary, seed=101)
        metrics, stage, move = assess(model, test)
        runs[name] = {"validation_selection_score": score, "selected_epoch": epoch,
                      "validation_history": history, "test": metrics,
                      "predictions": [{"image": Path(row["image"]).name, "reference_stage": v1.STAGES[row["label"]],
                                       "stage": v1.STAGES[i], "ref_mm": row["action"], "predict_mm": m}
                                      for row, i, m in zip(splits["test"], stage, move)]}
        states[name] = model.state_dict()
        print(name, epoch, metrics, flush=True)
    selected = min(runs, key=lambda name: runs[name]["validation_selection_score"])
    save_file({k: value.detach().cpu() for k, value in states[selected].items()},
              args.output / "near_model.safetensors")
    v1.write(args.output / "comparison.json", {
        "kind": "near_camera_training_experiment", "runtime_inputs": ["RGB", "joint_positions", "medicine_id"],
        "sources": str(args.checkpoint / "dataset_manifest.json"), "selected": selected, "runs": runs,
        "counts": {k: {"images": len(v), "actions": sum(r["action"] is not None for r in v),
                       "geometry_labels": sum(r["geometry"] is not None for r in v),
                       "stages": Counter(v1.STAGES[r["label"]] for r in v)} for k, v in splits.items()},
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    })


if __name__ == "__main__":
    main()
