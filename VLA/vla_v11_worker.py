"""GPU worker for versioned box proposals, language, hover and near/lift decisions."""
import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sys
from time import monotonic

from PIL import Image
import numpy as np
import torch
from safetensors.torch import load_file

import train_first_frame_v11 as v11
import train_full_chain_v1 as v1
from replay_smolvla_local import load_predictor
from annotate_near_images import CONTEXT, encode_centerline
from export_demos import TASKS
from vla_versions import BOX_DIR, HOVER_DIR, LANGUAGE_DIR, LANGUAGE_VERSIONS, V12_BOX_VERSIONS, WORKER_VERSIONS

from io import BytesIO
from vla_versions import BOARD_VERSIONS, NEAR_DIR


class Policy:
    def __init__(self, first, full, near, backbone, *, root, versions):
        self.full = full
        self.near_path = near
        self.backbone = backbone
        self.near = None
        self.meta = v1.read(first / "evaluation.json")
        self.metrics = v1.read(full / "manifest.json")["metrics"]
        self.versions = tuple(versions)
        if "3.3" in versions:
            versions=tuple(dict.fromkeys((*versions,"3.2")))
        if set(versions).intersection({"3.0","3.1","3.2","3.3"}):
            versions=tuple(dict.fromkeys((*versions,"2.41")))
        if V12_BOX_VERSIONS.intersection(versions):
            import train_first_frame_v12 as boxes
            path = root / "training" / BOX_DIR
            self.box_meta = v1.read(path / "evaluation.json")
            if Path(self.box_meta["base"]).resolve() != Path(self.meta["base"]).resolve():
                raise ValueError("V1.2 首图权重与预接近模型使用的视觉底座不同")
            self.encoder = boxes.GridEncoder(Path(self.meta["base"]), backbone)
            self.target_v12 = boxes.Dense(self.box_meta["width"]).cuda().eval()
            self.target_v12.load_state_dict(load_file(path / "box_head.safetensors"))
        else:
            self.encoder = v1.Encoder(Path(self.meta["base"]), backbone)
        if any(version not in V12_BOX_VERSIONS for version in versions):
            self.target = self.load(first, "target", 3, 5)
        if LANGUAGE_VERSIONS.intersection(versions):
            from train_smolvla_language_v116 import make_head
            weights = load_file(root / "training" / LANGUAGE_DIR / "language_head.safetensors")
            self.language = make_head(weights["0.weight"].numel()).eval()
            self.language.load_state_dict(weights)
            self.tokenizer = self.encoder.vision.processor.tokenizer
            self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"
        self.hover = self.load(first, "hover", 13, 4)
        if set(versions).intersection({"2.2","2.3","2.31","2.4","2.41"}):
            from native22 import Direct22
            self.direct22=Direct22(self.encoder,root/"training")
        if set(versions).intersection({"2.3","2.31","2.4","2.41"}):
            from policy23 import Direct23
            folder=root/"training"/"V2.3_20261215"
            self.direct23=Direct23(self.direct22,folder)
            self.target23=boxes.Dense(self.box_meta["width"]).cuda().eval()
            self.target23.load_state_dict(load_file(folder/"box.safetensors"))
        if set(versions).intersection({"2.31","2.4","2.41"}):
            self.target231=boxes.Dense(self.box_meta["width"]).cuda().eval()
            self.target231.load_state_dict(load_file(root/"training"/"V2.31_20261215"/"mix.safetensors"))
        if set(versions).intersection({"2.1","2.2","2.3","2.31","2.4","2.41"}):
            from policy21 import Policy21
            self.v21=Policy21(self.encoder,root/"training"/"V2.1_20261214")
        self.observers={}
        for observation_version in set(versions).intersection({"2.4","2.41"}):
            from observe24 import Decision
            folder=root/"training"/("V2.41_20261216" if observation_version=="2.41" else "V2.4_20261215")
            observer=Decision(self.box_meta["width"]).cuda().eval()
            if observation_version=="2.4":observer.load_state_dict(load_file(folder/"active.safetensors"))
            down=None
            if observation_version=="2.41":
                down=Decision(self.box_meta["width"]).cuda().eval()
                down.load_state_dict(load_file(folder/"candidate_d.safetensors"))
                observer.load_state_dict(load_file(folder.parent/"V2.4_20261215"/"active.safetensors"))
            self.observers[observation_version]=(observer,v1.read(folder/"active_motion.json"),down)
        if "2.1-direct" in versions:
            from direct21 import Direct21
            self.experimental=Direct21(self.encoder,root/"training"/"V2.1_20261214")
            from v20_policy import V20,DIR
            self.direct21=V20(self.encoder,root/"training"/DIR,refine=False)
        if "2.0" in versions:
            from v20_policy import V20,DIR
            self.v20=V20(self.encoder,root/"training"/DIR)
        if "1.4" in versions:
            with np.load(Path(__file__).with_name(NEAR_DIR)/"near.npz") as data:
                self.distance_head = dict(data)
        if BOARD_VERSIONS.intersection(versions):
            correction = v1.read(Path(__file__).with_name(HOVER_DIR) / "hover_calibration.json")
            self.hover_weights = np.asarray(correction["weights"], dtype=float)
            if self.hover_weights.shape != (4, 3) or not np.isfinite(self.hover_weights).all():
                raise ValueError("V1.3 悬停校正参数无效")
        if set(versions).intersection({"3.0","3.1","3.2","3.3"}):
            from bottle30 import BottlePolicy
            self.bottle=BottlePolicy(root/"training"/"V3.0_20261217",self.box_meta["width"])
        if set(versions).intersection({"3.1","3.2","3.3"}):
            from hover31 import Hover31
            self.hover31=Hover31(root/"training"/"V3.1_20261217")
        if "3.3" in versions:
            from height33 import D
            self.target33=boxes.Dense(self.box_meta["width"]).cuda().eval()
            self.target33.load_state_dict(load_file(root/"training"/D.name/"box.safetensors"))
            self.height33=v1.read(D/"height.json")
        if "3.2" in versions:
            from policy32 import Adapt32
            self.adapt32=Adapt32(root/"training"/"V3.2_20261217",self.box_meta["width"])
        self.cache = OrderedDict()

    def load(self, path, name, inputs, outputs):
        model = v11.Predictor(self.meta["channels"], inputs, outputs).cuda()
        model.load_state_dict(load_file(path / f"{name}.safetensors"))
        return model

    def process(self, req, version):
        stage = req["stage"]
        if version=="3.3":
            if stage in ("propose","hover"):
                from height33 import combine, measure_pair
                from train_first_frame_v12 import decode
                with torch.inference_mode():
                    grid=self.encoder.features([req["image"]],relative=True)
                    def boxes33(head):
                        scores,rects=decode(head(grid),relative=True)
                        return dict(scores=scores[0].tolist(),boxes=rects[0].tolist())
                    candidates=combine(boxes33(self.target231),boxes33(self.target33),v11.MEDICINES)
                if stage=="propose":
                    return {"boxes":candidates}
                scene=measure_pair(req,candidates,self.height33)
                return self.hover31.predict(self,req,scene,req["box"],req["target"],req["start"])
            return self.process(req,"3.2")
        if version=="3.2":
            if stage=="bottle_first":
                return self.adapt32.first(self,req)
            answer=self.process(req,"3.1")
            return self.adapt32.near(answer,stage) if stage in ("near","bottle_near") else answer
        if version=="3.1":
            if stage=="hover":
                from measure_support import measure
                scene=measure(req["image"],req["state"],req["box"],req["target"])
                return self.hover31.predict(self,req,scene,req["box"],req["target"],req["start"])
            if stage=="bottle_first":
                return self.bottle.process(self,req,hover31=self.hover31)
            version="3.0"
        if version=="3.0":
            if stage.startswith("bottle_"):
                return self.bottle.process(self,req)
            version="2.41"
        if stage == "language" and version in LANGUAGE_VERSIONS:
            return self.interpret(req["instruction"])
        image = req["image"]
        if version in ("2.4","2.41") and stage=="observe":
            from observe24 import ACTIONS,TARGETS,features
            with torch.inference_mode():
                grid=self.encoder.features([image],relative=True)
                idx=torch.tensor([TARGETS.index(req["target"])],device=grid.device)
                observer,motions,down=self.observers[version]
                x=features(grid,self.target231(grid),idx)
                logits=observer(x)
                if down is not None:
                    logits[:,2]=down(x)[:,2]
                probs=logits.softmax(1)[0]
            action=ACTIONS[int(probs.argmax())]
            return dict(action=action,scores=dict(zip(ACTIONS,probs.tolist())),
                        motion=motions.get(action))
        if version in ("2.1","2.1-direct","2.2","2.3","2.31","2.4","2.41"):
            if version in ("2.3","2.31","2.4","2.41") and stage=="near":return self.direct23.near(req)
            if version=="2.2" and stage=="near":return self.direct22.near(req)
            if version=="2.1-direct":
                if stage=="near":return self.experimental.near(req,self.direct21)
                if stage=="hover":return self.experimental.hover(req)
            if stage=="near":return self.v21.near(req)
            if stage=="hover":return self.v21.hover(req)
        if version=="2.0" and stage in ("select","near_action","trial_lift","trial_verify","hover"):
            task={"select":0,"hover":1,"near_action":2,"trial_lift":3,"trial_verify":4}[stage]
            pred=self.v20.infer(task,scene=req,image=image,state=[500]*6 if task==0 else req["state"],
                                instruction=req["instruction"],previous=req.get("previous"))
            if stage=="near_action":
                return dict(candidate="smolvla_expert_v20",**pred)
            if stage!="hover":
                return pred
        if stage == "propose" and version in V12_BOX_VERSIONS:
            return self.propose_v12(image,version)
        if stage == "near_action":
            if version == "1.4":
                from near_v14 import estimate, movement
                remaining = estimate(self.distance_head, self.encoder.images([image])[0],
                                     req["state"],req["target"],req["top_mm"],req["up"])
                return dict(candidate="near_distance_v14",remaining_mm=remaining.tolist(),
                            delta_mm=movement(remaining,self.distance_head["gain"]).tolist())
            delta = self.near_action(image, req)
            return {"delta_mm": delta, "candidate": self.near[0]}
        for path in (image, req.get("previous")):
            if not path:
                continue
            if path not in self.cache:
                self.cache[path] = self.encoder.images([path])[0]
            self.cache.move_to_end(path)
            if len(self.cache) > 32:
                self.cache.popitem(last=False)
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
            if version in BOARD_VERSIONS:
                from train_hover_v13 import corrected_goal
                corrected = corrected_goal(goal, req["top_mm"], req["up"], self.hover_weights)
                if version=="2.0":
                    return dict(goal=corrected.tolist(),expert_xyz_mm=pred["xyz"],uncorrected_goal=goal.tolist())
                return {"goal": corrected.tolist(), "uncorrected_goal": goal.tolist()}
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
            if version in ("2.1","2.1-direct","2.2","2.3","2.31","2.4","2.41"):
                from verify21 import evidence
                from hold21 import check
                tracked=evidence(req["previous"],image)
                observation=check(req["previous_state"],req["state"],tracked)
                return dict(confirmed=observation['candidate'] and bool(np.argmax(scores)==1),
                            scores=scores.tolist(),tracked=tracked,observation=observation)
            return {"confirmed": bool(np.argmax(scores) == 1), "scores": scores.tolist()}
        if stage == "lift":
            return {"delta_mm": self.scores("lift", image_features, state).tolist()}
        raise ValueError(f"Unknown stage '{stage}'")

    @torch.inference_mode()
    def propose_v12(self, image, version=None):
        from train_first_frame_v12 import decode
        relative = self.box_meta["relative"]
        head=self.target231 if version in ("2.31","2.4","2.41") else self.target23 if version=="2.3" else self.target_v12
        scores, boxes = decode(head(self.encoder.features([image], relative=relative)),
                               relative=relative)
        return {"boxes": [
            {"profile_id": key, "box": box.tolist(), "score": float(score)}
            for key, box, score in zip(v11.MEDICINES, boxes[0], scores[0])
            if score >= self.box_meta["threshold"] and np.isfinite(box).all()
            and box[0] < box[2] and box[1] < box[3]
        ]}

    @torch.inference_mode()
    def interpret(self, instruction):
        from train_smolvla_language_v116 import representations
        encoded = representations(self.encoder.vision.vlm, self.tokenizer, [instruction])
        index = int(self.language(encoded).argmax(1).item())
        return {"profile_id": v11.MEDICINES[index] if index < len(v11.MEDICINES) else None}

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


class InferenceHandler(BaseHTTPRequestHandler):
    def reply(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            pass

    def do_GET(self):
        if self.path == "/ready":
            self.reply({"ready": self.server.policy.versions[0], "versions": self.server.policy.versions,
                        "direct_near21":hasattr(self.server.policy,"direct21"),
                        "load_seconds": self.server.load_seconds})
        else:
            self.reply({"error": "Unknown endpoint"}, 404)

    def do_POST(self):
        if self.path != "/infer":
            self.reply({"error": "Unknown endpoint"}, 404)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 65536:
                raise ValueError("Expected a JSON request of at most 64 KiB")
            self.connection.settimeout(5)
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict):
                raise ValueError("Expected a JSON object")
            # Camera paths are unique per capture. A caller can also reuse a
            # filename, so invalidate stale features when its file changes.
            for key in ("image", "previous"):
                path = request.get(key)
                if isinstance(path, str) and path:
                    path = str(Path(path).resolve())
                    stamp = Path(path).stat().st_mtime_ns
                    request[key] = path
                    if self.server.image_stamps.get(path) != stamp:
                        self.server.policy.cache.pop(path, None)
                    self.server.image_stamps[path] = stamp
                    self.server.image_stamps.move_to_end(path)
                    if len(self.server.image_stamps) > 32:
                        self.server.image_stamps.popitem(last=False)
            version = request.get("version", self.server.policy.versions[0])
            if version not in self.server.policy.versions:
                raise ValueError(f"VLA {version} is not loaded by this service")
            self.reply(self.server.policy.process(request, version))
        except Exception as error:
            self.reply({"error": str(error)}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("first", nargs="?", type=Path)
    parser.add_argument("--version", choices=WORKER_VERSIONS, help="Limit the worker to one version")
    parser.add_argument("--serve", type=int, metavar="PORT", help="Keep models loaded on 127.0.0.1")
    args = parser.parse_args()
    if args.serve is not None and not 1 <= args.serve <= 65535:
        parser.error("--serve requires a port from 1 to 65535")
    os.environ["HF_HUB_OFFLINE"] = "1"
    root = args.root
    version = WORKER_VERSIONS[args.version or "1.1"]
    os.environ.setdefault("HF_HOME", str(root / "hf-cache"))
    first = args.first or Path(os.getenv("GRASP_VLA11_MODEL", str(root / "training/V1.1_first_frame_20261210_run2")))
    paths = (first, root / "training/V1.0_20261210_refined", root / "models/latest/smolvla-medarm",
             root / "models/smolvlm2-4cde9d2")
    if args.serve is not None:
        with HTTPServer(("127.0.0.1", args.serve), InferenceHandler) as server:
            started = monotonic()
            print("正在加载首图、预接近和近图模型", flush=True)
            versions = (version,) if args.version else tuple(dict.fromkeys(WORKER_VERSIONS.values()))
            if not args.version:
                versions=tuple(v for v in versions if v not in ("2.1-direct","2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"))
            if not args.version and not all((root/"training"/"V2.1_20261214"/name).is_file()
                    for name in ("guard.pt","vision.npz","guard.npz")):
                versions=tuple(v for v in versions if v!="2.1")
            if not args.version and "2.0" in versions:
                from v20_policy import DIR
                if not all((root/"training"/DIR/name).is_file() for name in
                           ("expert2.safetensors","adapter.safetensors","local.safetensors","distance.npz")):
                    versions=tuple(v for v in versions if v!="2.0")
            server.policy = Policy(*paths, root=root, versions=versions)
            if set(versions)-{"1.4","2.0","2.1","2.1-direct","2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"}:
                server.policy.load_near()
            server.image_stamps = OrderedDict()
            server.load_seconds = monotonic() - started
            print(f"READY VLA {', '.join(versions)} http://127.0.0.1:{args.serve} 加载耗时 {server.load_seconds:.2f} 秒", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    model = Policy(*paths, root=root, versions=(version,))
    print(json.dumps({"ready": version}), flush=True)
    for line in sys.stdin:
        try:
            answer = model.process(json.loads(line), version)
        except Exception as error:
            answer = {"error": str(error)}
        print(json.dumps(answer, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
