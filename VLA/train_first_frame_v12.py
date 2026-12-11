"""Train V1.2 first-frame box localization on archived board photos."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from safetensors.torch import save_file, load_file

import train_full_chain_v1 as v1
import train_first_frame_v11 as old

GRID = 8
SIZE = np.array([640., 480., 640., 480.])


def dataset(previous):
    history = v1.read(previous.parent / "V1.0_20261210_refined/dataset_manifest.json")
    baseline = v1.read(previous / "evaluation.json")["target_test"]["K210"]["rows"]
    held = {(r["image"], r["target"]): r for r in baseline}
    frames = {}
    for path in sorted(v1.REPORTS.glob("*commissioning*.json")):
        data = v1.read(path)
        image = v1.local(data.get("image"))
        if not image:
            continue
        boxes = (data.get("detection") or {}).get("boxes", [])
        labels = {b["class_id"]: b["xyxy"] for b in boxes
                  if b.get("class_id") in range(3) and b.get("confidence",0) >= .65}
        if boxes and len(labels) != len(boxes):
            continue
        if labels:
            frames[str(image)] = (labels, len(labels), "historical_detector")
    for row in history:
        if row.get("task") != "target":
            continue
        path = row["image"]
        if path not in frames:
            frames[path] = ({old.MEDICINES.index(row["target"]): row["label"]}, 1, "historical_target")
    for row in history:
        if row.get("task") == "target":
            path = row["image"]
            labels, count, source = frames[path]
            key = (Path(path).name, row["target"])
            if key in held:
                labels[old.MEDICINES.index(row["target"])] = held[key]["expected"]
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100))
    result = []
    known = set()
    for path, (labels,count,source) in sorted(frames.items()):
        photo = Path(path)
        digest = v1.fingerprint(photo)
        if digest in known:
            continue
        known.add(digest)
        image = cv2.imdecode(np.frombuffer(photo.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (480,640):
            continue
        if len(detector.detectMarkers(image)[0]) < 4:
            continue
        date = photo.parent.name
        common = any((photo.name, key) in held for key in old.MEDICINES)
        split = "test" if date in ("20261130","20261204") or common else "val" if date=="20261202" else "train"
        result.append(dict(path=path, labels=labels, count=count, source=source, split=split,
                           common=common, digest=digest))
    return result, held


class Dense(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(width,96,1), nn.GroupNorm(8,96), nn.GELU(),
                                    nn.Conv2d(96,96,3,padding=1),nn.GELU(),nn.Conv2d(96,15,1))

    def forward(self, image):
        return self.layers(image).reshape(-1,3,5,GRID,GRID)


class GridEncoder(v1.Encoder):
    @torch.inference_mode()
    def features(self, paths, *, relative):
        pixels = []
        for path in paths:
            with Image.open(path) as image:
                pixels.append(torch.from_numpy(np.array(image.convert("RGB"))).permute(2,0,1))
        batch={"observation.images.k210":torch.stack(pixels).cuda().float().div_(255)}
        imgs,_=self.model.prepare_images(batch)
        tokens=self.vision.embed_image(imgs[0]).float()
        side=math.isqrt(tokens.shape[1])
        grid = nn.functional.adaptive_avg_pool2d(tokens.transpose(1,2).reshape(len(paths),-1,side,side),(GRID,GRID))
        if relative:
            rgb = nn.functional.adaptive_avg_pool2d(batch["observation.images.k210"], (GRID*4, GRID*4))
            rgb = nn.functional.pixel_unshuffle(rgb, 4)
            grid = torch.cat((grid, rgb * 3), dim=1)
        return grid.clone()


def annotations(rows):
    heat=torch.zeros((len(rows),3,GRID,GRID),device="cuda")
    labels=[]
    for i,r in enumerate(rows):
        for key,b in r["labels"].items():
            c=int(key)
            box=np.array(b)/SIZE
            x,y=np.clip(((box[:2]+box[2:])/2*GRID).astype(int),0,GRID-1)
            heat[i,c,y,x]=1
            labels.append((i,c,y,x,box))
    return heat,labels


def decode(pred, *, relative):
    flat=pred[:,:,0].flatten(2)
    idx=flat.argmax(2)
    coords=pred[:,:,1:].flatten(3)
    box=coords.gather(3,idx[:,:,None,None].expand(-1,-1,4,1)).squeeze(3)
    if relative:
        x,y=(idx % GRID+.5)/GRID,(idx // GRID+.5)/GRID
        box=(box+torch.stack((x,y,x,y),dim=-1)).clamp(0,1)
    else:
        box=box.sigmoid()
    return flat.amax(2).sigmoid().cpu().numpy(), (box.cpu().numpy()*SIZE)


def score_sets(rows,new,prior,held):
    details=[]
    for i,row in enumerate(rows):
        for key,ref in row["labels"].items():
            c=int(key); target=old.MEDICINES[c]; a=np.array(ref)
            found=[]
            for scores,boxes,threshold in (prior,new):
                b=boxes[i,c]
                center=(b[:2]+b[2:])/2
                cross=np.maximum(np.minimum(b[2:],a[2:])-np.maximum(b[:2],a[:2]),0).prod()
                iou=cross/max(np.maximum(b[2:]-b[:2],0).prod()+np.prod(a[2:]-a[:2])-cross,1)
                present=bool(scores[i,c]>=threshold)
                inside=bool((center>=a[:2]).all() and (center<=a[2:]).all())
                others=[np.asarray(v) for k,v in row["labels"].items() if int(k)!=c]
                exclusive=inside and not any(((center>=v[:2])&(center<=v[2:])).all() for v in others)
                found.append(dict(box=b.tolist(),iou=float(iou),error=float(np.linalg.norm(center-(a[:2]+a[2:])/2)),
                                  accepted=present,inside=inside and present,exclusive=exclusive and present))
            details.append(dict(path=row["path"],target=target,ref=ref,count=row["count"],source=row["source"],
                                common=(Path(row["path"]).name,target) in held,v11=found[0],v12=found[1]))
    return details


def summary(details):
    result={}
    for cohort,rows in (("all",details),("multi",[r for r in details if r["count"]>1]),
                        ("common",[r for r in details if r["common"]])):
        if not rows:
            continue
        result[cohort]={}
        for k in ("v11","v12"):
            a=[r[k] for r in rows]
            result[cohort][k]=dict(count=len(a),center=sum(x["inside"] for x in a),
              unique=sum(x["exclusive"] for x in a),iou=float(np.mean([x["iou"] if x["accepted"] else 0 for x in a])),
              median_error_px=float(np.median([x["error"] for x in a])),
              iou50=sum(x["accepted"] and x["iou"]>=.5 for x in a),
              iou75=sum(x["accepted"] and x["iou"]>=.75 for x in a))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--relative",action="store_true")
    p.add_argument("--predict", nargs="+", type=Path, help="Evaluate saved V1.2 weights on photos")
    a=p.parse_args()
    relative=a.relative
    os.environ["HF_HUB_OFFLINE"]="1"
    if a.predict:
        meta=v1.read(a.output/"evaluation.json")
        relative=meta.get("relative",False)
        encoder=GridEncoder(Path(meta["base"]),Path(meta["backbone"]))
        model=Dense(meta["width"]).cuda()
        model.load_state_dict(load_file(a.output/"box_head.safetensors"))
        model.eval()
        with torch.inference_mode():
            scores,boxes=decode(model(encoder.features(a.predict, relative=relative)), relative=relative)
        for path, image_scores, image_boxes in zip(a.predict,scores,boxes):
            print(json.dumps({"image":str(path),"candidates":[
                {"target":target,"score":float(score),"box":box.tolist()}
                for target,score,box in zip(old.MEDICINES,image_scores,image_boxes)
                if score>=meta["threshold"]]},ensure_ascii=False))
        return
    a.output.mkdir(parents=True)
    # V1.0 supplies original K210 observations; V1.1 supplies its test frame list.
    rows, held=dataset(a.previous)
    splits={s:[r for r in rows if r["split"]==s] for s in ("train","val","test")}
    print("images",{s:(len(r),sum(i["count"]>1 for i in r)) for s,r in splits.items()},flush=True)
    meta=v1.read(a.previous/"evaluation.json")
    enc=GridEncoder(Path(meta["base"]),Path(meta["backbone"]))
    cache={}
    for key,subset in splits.items():
        paths=[r["path"] for r in subset]
        cache[key]=torch.cat([enc.features(paths[i:i+8], relative=relative) for i in range(0,len(paths),8)])
    test_paths=[r["path"] for r in splits["test"]]
    test_features={}
    for start in range(0,len(test_paths),8):
        part=test_paths[start:start+8]
        test_features.update(zip(part, enc.images(part)))
    original=old.Predictor(meta["channels"],3,5).cuda()
    original.load_state_dict(load_file(a.previous/"target.safetensors"))
    queries=[{"image":path,"target":key} for path in test_paths for key in old.MEDICINES]
    score,box=old.targets(original,old.selection_input(queries,test_features))
    prior=(score.cpu().numpy().reshape(-1,3),box.cpu().numpy().reshape(-1,3,4)*SIZE,meta["presence_threshold"])
    torch.manual_seed(112)
    model=Dense(cache["train"].shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    best=None
    history=[]
    for epoch in range(1,61 if relative else 81):
        model.train()
        ix=torch.randperm(len(splits["train"])).tolist()
        for start in range(0,len(ix),16):
            indices=ix[start:start+16]
            heat,labels=annotations([splits["train"][i] for i in indices])
            logits=model(cache["train"][indices])
            raw=logits[:,:,0]
            weight=1+19*heat
            values=torch.stack([logits[i,c,1:,y,x] for i,c,y,x,_ in labels])
            if relative:
                anchors=torch.tensor([[(x+.5)/GRID,(y+.5)/GRID]*2 for _,_,y,x,_ in labels],device="cuda")
                values=values+anchors
            else:
                values=values.sigmoid()
            boxes=torch.tensor(np.stack([b for *_,b in labels]),device="cuda",dtype=torch.float32)
            loss=nn.functional.binary_cross_entropy_with_logits(raw,heat,weight=weight)+15*nn.functional.smooth_l1_loss(values,boxes)
            opt.zero_grad();loss.backward();opt.step()
        if epoch%5:
            continue
        model.eval()
        with torch.no_grad():
            s,b=decode(model(cache["val"]), relative=relative)
        checks=score_sets(splits["val"],(s,b,.25),(s,b,.25),{})
        stats=summary(checks)["multi"]["v12"]
        history.append(dict(epoch=epoch,**stats))
        rank=(stats["iou"],stats["iou75"],stats["unique"])
        if best is None or rank>best[0]:
            best=(rank,epoch,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[2]);model.eval()
    with torch.no_grad():
        s,b=decode(model(cache["test"]), relative=relative)
    new=(s,b,.25)
    details=score_sets(splits["test"],new,prior,held)
    v1.write(a.output/"evaluation.json",dict(epoch=best[1],history=history,summary=summary(details),rows=details,
       images={s:dict(total=len(r),multi=sum(i["count"]>1 for i in r),
                     targets=sum(len(i["labels"]) for i in r),sources=Counter(i["source"] for i in r)) for s,r in splits.items()},
       base=meta["base"],backbone=meta["backbone"],width=cache["train"].shape[1],threshold=.25,relative=relative))
    v1.write(a.output/"dataset_manifest.json",rows)
    save_file(best[2],a.output/"box_head.safetensors")
    print("selected",best[1],summary(details),flush=True)


if __name__=="__main__":
    main()
