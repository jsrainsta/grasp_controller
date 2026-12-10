"""Train and evaluate the V1.1 first-frame and pre-approach models offline."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file, save_file
from torch import nn

import train_full_chain_v1 as v1

SIZE = np.array([640, 480, 640, 480])
MEDICINES = v1.TARGETS[:3]
SPLITS = ("train", "val", "test")


def usable_box(box):
    return len(box) == 4 and min(box[2:]) > 0 if box is not None else False


def target_rows(history):
    history = [dict(row, origin="K210") for row in history if row["task"] == "target"]
    dataset = v1.ROOT / "yolo/dataset"
    images = {path.name: path for path in (dataset / "compressed_640480_detect").rglob("*.jpg")}
    used = {v1.fingerprint(Path(row["image"])): row["split"] for row in history}
    rows = list(history)
    for line in (dataset / "medicine-boxes.ndjson").read_text(encoding="utf-8-sig").splitlines():
        record = json.loads(line)
        image = images.get(record.get("file"))
        if image is None or record.get("split") not in SPLITS:
            continue
        with Image.open(image) as photograph:
            if photograph.size != (640, 480):
                continue
        boxes = (record.get("annotations") or {}).get("boxes", [])
        if not boxes:
            continue   # Unlabelled images give no reliable negative supervision.
        digest = v1.fingerprint(image)
        if digest in used:
            continue
        used[digest] = record["split"]
        for cls, medicine in enumerate(MEDICINES):
            labeled = [box[1:] for box in boxes if len(box) == 5 and int(box[0]) == cls and usable_box(box[1:])]
            rect = max(labeled, key=lambda box: box[2] * box[3], default=None)
            if rect:
                x, y, w, h = rect
                xyxy = np.clip(np.array([x-w/2, y-h/2, x+w/2, y+h/2]), 0, 1) * SIZE
            else:
                xyxy = None
            rows.append(dict(image=str(image.resolve()), target=medicine, label=None if xyxy is None else xyxy.tolist(),
                             split=record["split"], origin="YOLO annotations"))
    return rows


def hover_rows(history):
    groups = {r["scene"]: r["split"] for r in history}
    gold = {r["scene"]: r for r in history if r["task"] == "hover"}
    result = []
    known = set()
    for path in sorted(v1.REPORTS.glob("hover_*.json"), reverse=True):
        report = v1.read(path)
        source = v1.local(report.get("source"))
        tcp = v1.local(report.get("tcp_profile"))
        frames = report.get("captures") or []
        if not (source and tcp and frames and report.get("hover_motion_completed")):
            continue
        scene = str(source)
        if scene in known:
            continue
        first = v1.read(source)
        start, end = v1.joints(first), v1.joints(frames[-1])
        image = v1.local(first.get("image"))
        medicine = v1.target_of(first)
        if not (start and end and image and medicine in MEDICINES):
            continue
        pose = v1.xyz_pitch(start, np.array(v1.read(tcp)["offset_tool_cm"]))
        verified_row = gold.get(scene)
        if verified_row and not report.get("near_tracking_accepted"):
            continue
        label = verified_row["label"] if verified_row else v1.xyz_pitch(end, np.array(v1.read(tcp)["offset_tool_cm"]))
        known.add(scene)
        result.append(dict(image=str(image), split=groups.get(scene, "train"), state=start, target=medicine,
                           start=pose, scene=scene, label=label,
                           old_test=bool(verified_row and verified_row["split"] == "test"),
                           near_accepted=bool(report.get("near_tracking_accepted"))))
    return result


class Predictor(nn.Module):
    def __init__(self, channels, inputs, outputs):
        super().__init__()
        self.image = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 32), nn.GELU())
        self.head = nn.Sequential(nn.Linear(512 + inputs, 128), nn.LayerNorm(128),
                                  nn.GELU(), nn.Dropout(.15), nn.Linear(128, outputs))

    def forward(self, rgb, extra):
        return self.head(torch.cat((self.image(rgb).flatten(1), extra), dim=1))


def tensor(data):
    return torch.as_tensor(np.array(data), dtype=torch.float32, device="cuda")


def inputs(rows, cache, extras):
    rgb = np.stack([cache[row["image"]] for row in rows])
    return tensor(rgb.reshape(len(rows), -1, 16).transpose(0, 2, 1)), tensor(extras)


def selection_input(rows, cache):
    return inputs(rows, cache, [np.eye(3)[MEDICINES.index(r["target"])] for r in rows])


def target_tensors(rows, cache):
    x, extra = selection_input(rows, cache)
    present = tensor([r["label"] is not None for r in rows])
    box = tensor([r["label"] if r["label"] is not None else [0.] * 4 for r in rows]) / tensor(SIZE)
    return x, extra, present, box


def to_box(output):
    corners = output[:, 1:].sigmoid()
    return torch.cat((torch.minimum(corners[:, :2], corners[:, 2:]),
                      torch.maximum(corners[:, :2], corners[:, 2:])), dim=1)


@torch.inference_mode()
def targets(model, data):
    model.eval()
    output = model(*data[:2])
    return output[:, 0].sigmoid(), to_box(output)


def target_loss(output, presence, box):
    loss = nn.functional.binary_cross_entropy_with_logits(output[:, 0], presence)
    positive = presence.bool()
    if positive.any():
        loss += 12 * nn.functional.smooth_l1_loss(to_box(output)[positive], box[positive])
    return loss


def target_metrics(rows, prob, boxes, threshold):
    accepted = prob >= threshold
    truth = np.array([r["label"] is not None for r in rows])
    selected = boxes * SIZE
    scores = []
    for r, box, ok in zip(rows, selected, accepted):
        correct = not bool(ok) if r["label"] is None else False
        iou = None
        inside = None
        exclusive = None
        if r["label"] is not None:
            ref = np.asarray(r["label"])
            point = (box[:2] + box[2:]) / 2
            inside = bool(ok and np.all(point >= ref[:2]) and np.all(point <= ref[2:]))
            other = [e["xyxy"] for e in r.get("candidates", []) if not np.allclose(e["xyxy"], ref)]
            if other:
                exclusive = inside and not any(np.all(point >= b[:2]) and np.all(point <= b[2:]) for b in other)
            overlap = np.maximum(np.minimum(ref[2:], box[2:]) - np.maximum(ref[:2], box[:2]), 0).prod()
            union = np.prod(ref[2:] - ref[:2]) + np.prod(box[2:] - box[:2]) - overlap
            iou = float(overlap / max(float(union), 1e-8))
            correct = bool(ok and iou >= .5)
        scores.append(dict(image=Path(r["image"]).name, target=r["target"], expected=r["label"],
                           accepted=bool(ok), box=box.tolist(), correct=correct, iou=iou,
                           center_inside=inside, target_only=exclusive))
    metrics = dict(items=len(rows), positive=int(truth.sum()), negative=int((~truth).sum()),
                   positive_center=sum(r["center_inside"] is True for r in scores),
                   positive_iou_50=sum(r["correct"] and r["iou"] is not None for r in scores),
                   absent_rejected=int((~accepted & ~truth).sum()),
                   multi=int(sum(r["target_only"] is not None for r in scores)),
                   multi_target_only=sum(r["target_only"] is True for r in scores))
    return metrics, scores


def fit_epochs(train, val, build, loss_fn, score_fn, epochs):
    torch.manual_seed(147)
    model = build().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.025)
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(train[0]), device="cuda").split(32):
            loss = loss_fn(model(train[0][idx], train[1][idx]), *[a[idx] for a in train[2:]])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0:
            value, details = score_fn(model, val)
            history.append(dict(epoch=epoch, score=value, **details))
            if best is None or value < best[0]:
                best = value, epoch, details, {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
    model.load_state_dict(best[3])
    return model, best[1], best[2], history


def hover_input(rows, cache, boxes):
    extra = [np.r_[(np.array(r["state"]) - 500) / 150,
                   np.eye(3)[MEDICINES.index(r["target"])], boxes[r["image"]]] for r in rows]
    return inputs(rows, cache, extra)


def hover_data(rows, cache, boxes, baseline, scale):
    return (*hover_input(rows, cache, boxes), tensor([(np.array(r["label"]) - r["start"] - baseline) / scale
                                                       for r in rows]),
            tensor([1. if r["near_accepted"] else .4 for r in rows]))


def hover_loss(prediction, label, weights):
    return (nn.functional.smooth_l1_loss(prediction, label, reduction="none").mean(1) * weights).mean()


@torch.inference_mode()
def hover_eval(model, data, rows, center, scale):
    model.eval()
    raw = model(*data[:2]).cpu().numpy() * scale + center
    return np.array([r["start"] for r in rows]) + raw


def hover_metrics(rows, pred):
    delta = pred - np.array([r["label"] for r in rows])
    dist = np.linalg.norm(delta[:, :3], axis=1)
    return dict(count=len(rows), mean_mm=float(dist.mean()), maximum_mm=float(dist.max()),
                xyz_mae_mm=np.abs(delta[:, :3]).mean(0).tolist(),
                pitch_mae_deg=float(np.abs(delta[:, 3]).mean()),
                within_mm={str(t): int((dist <= t).sum()) for t in (5, 10, 15, 20)})


def predict(directory, image, medicine, state=None):
    """Return first-frame proposals from RGB and optional joint-derived arm state."""
    meta = v1.read(directory / "evaluation.json")
    model = Predictor(meta["channels"], 3, 5).cuda()
    model.load_state_dict(load_file(directory / "target.safetensors"))
    image = str(Path(image).resolve())
    row = {"target": medicine, "image": image}
    encoder = v1.Encoder(Path(meta["base"]), Path(meta["backbone"]))
    cache = {image: encoder.images([image])[0]}
    probability, boxes = targets(model, selection_input([row], cache))
    score = float(probability[0])
    accepted = score >= meta["presence_threshold"]
    result = {"medicine": medicine, "present": accepted, "presence_score": score,
              "box_xyxy_px": (boxes[0].cpu().numpy() * SIZE).tolist() if accepted else None,
              "for_motion": False}
    if accepted and state is not None:
        if len(state) != 6 or not np.isfinite(state).all():
            raise ValueError("state must contain six finite servo readings in ID order")
        tcp_profile = v1.CAMERA / "calibration_boards/grasp_tcp_hover_candidate_20261105.json"
        offset = np.asarray(v1.read(tcp_profile)["offset_tool_cm"])
        start = v1.xyz_pitch(state, offset)
        hover = Predictor(meta["channels"], 13, 4).cuda()
        hover.load_state_dict(load_file(directory / "hover.safetensors"))
        row.update(state=state, start=start)
        data = hover_input([row], cache, {image: boxes[0].cpu().numpy()})
        goal = hover_eval(hover, data, [row], np.asarray(meta["hover_center"]),
                          np.asarray(meta["hover_scale"]))[0]
        result["hover_xyz_mm_pitch_deg"] = goal.tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", type=Path, help="JSON containing image, target and optionally six servo readings in state")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.preview:
        request = v1.read(args.preview)
        print(json.dumps(predict(args.output, request["image"], request["target"],
                                 request.get("state")), ensure_ascii=False))
        return
    manifest = v1.read(args.previous / "manifest.json")
    history = v1.read(args.previous / "dataset_manifest.json")
    old = v1.read(args.previous / "test_predictions.json")
    target = target_rows(history)
    hover = hover_rows(history)
    args.output.mkdir(parents=True, exist_ok=False)
    encoder = v1.Encoder(Path(manifest["base"]), Path(manifest["backbone"]))
    cache = {}
    paths = sorted({r["image"] for r in target + hover})
    for i in range(0, len(paths), 8):
        batch = paths[i:i+8]
        cache.update(zip(batch, encoder.images(batch)))
    print("Images:", len(paths), flush=True)
    td = {s: [r for r in target if r["split"] == s] for s in SPLITS}
    hd = {s: [r for r in hover if r["split"] == s] for s in SPLITS}
    channel = len(next(iter(cache.values()))) // 16

    def target_validation(model, data):
        prob, boxes = [a.cpu().numpy() for a in targets(model, data)]
        choices = []
        for threshold in (.2, .35, .5, .65):
            metrics, _ = target_metrics(td["val"], prob, boxes, threshold)
            good = (metrics["positive_iou_50"] / metrics["positive"]
                    + metrics["absent_rejected"] / metrics["negative"]) / 2
            choices.append((1 - good, {"threshold": threshold, **metrics}))
        return min(choices, key=lambda choice: choice[0])

    target_model, target_epoch, selected, target_history = fit_epochs(
        target_tensors(td["train"], cache), target_tensors(td["val"], cache),
        lambda: Predictor(channel, 3, 5), target_loss, target_validation, 80)

    target_scores = {}
    for origin in ("K210", "YOLO annotations"):
        rows = [r for r in td["test"] if r["origin"] == origin]
        prob, boxes = [a.cpu().numpy() for a in targets(target_model, selection_input(rows, cache))]
        metrics, individual = target_metrics(rows, prob, boxes, selected["threshold"])
        target_scores[origin] = {"metrics": metrics, "rows": individual}

    # Hover fitting uses model-predicted boxes for every split. Test boxes come from the
    # frozen first-frame head, never from the historical locator.
    _, box = targets(target_model, selection_input(hover, cache))
    boxes = dict(zip([r["image"] for r in hover], box.cpu().numpy()))
    center = np.median([np.subtract(r["label"], r["start"]) for r in hd["train"] if r["near_accepted"]], axis=0)
    scale = np.array([20., 25., 12., 8.])
    train = hover_data(hd["train"], cache, boxes, center, scale)
    val = hover_data(hd["val"], cache, boxes, center, scale)

    def hover_validation(model, data):
        stats = hover_metrics(hd["val"], hover_eval(model, data, hd["val"], center, scale))
        return stats["mean_mm"], stats

    hover_model, hover_epoch, _, hover_history = fit_epochs(
        train, val, lambda: Predictor(channel, 13, 4), hover_loss, hover_validation, 80)
    test = [r for r in hd["test"] if r["old_test"]]
    pred = hover_eval(hover_model, hover_input(test, cache, boxes), test, center, scale)
    old_hover = {r["scene"]: r["prediction"] for r in old if r["task"] == "hover"}
    extra_test = [r for r in hd["test"] if not r["old_test"]]
    extra_result = []
    if extra_test:
        extra_pred = hover_eval(hover_model, hover_input(extra_test, cache, boxes), extra_test, center, scale)
        extra_result = [{"image": Path(r["image"]).name, "near_accepted": r["near_accepted"],
                         "reference": r["label"], "predicted": p.tolist()} for r, p in zip(extra_test, extra_pred)]
    for name, model in (("target", target_model), ("hover", hover_model)):
        save_file({k: x.detach().cpu() for k, x in model.state_dict().items()},
                  args.output / f"{name}.safetensors")
    v1.write(args.output / "training_rows.json", {"target": target, "hover": hover})
    v1.write(args.output / "evaluation.json", {
        "version": "V1.1", "base": manifest["base"], "backbone": manifest["backbone"], "channels": channel,
        "images": len(paths), "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20,
        "target_epoch": target_epoch, "presence_threshold": selected["threshold"],
        "target_counts": {s: {origin: dict(Counter("present" if r["label"] is not None else "absent"
                                                   for r in rows if r["origin"] == origin))
                              for origin in ("K210", "YOLO annotations")} for s, rows in td.items()},
        "target_validation": target_history, "target_test": target_scores,
        "hover_epoch": hover_epoch, "hover_center": center.tolist(), "hover_scale": scale.tolist(),
        "hover_counts": {s: dict(Counter("near_accepted" if r["near_accepted"] else "near_unconfirmed"
                                        for r in rows)) for s, rows in hd.items()},
        "hover_validation": hover_history, "hover_test": hover_metrics(test, pred),
        "hover_previous": hover_metrics(test, [old_hover[r["scene"]] for r in test]),
        "hover_predictions": [{"image": Path(r["image"]).name, "expected": r["label"],
                               "v10": old_hover[r["scene"]], "v11": p.tolist()}
                              for r, p in zip(test, pred)], "hover_additional_test": extra_result,
        "for_motion": False,
    })
    print({o: r["metrics"] for o, r in target_scores.items()}, hover_metrics(test, pred), flush=True)


if __name__ == "__main__":
    main()
