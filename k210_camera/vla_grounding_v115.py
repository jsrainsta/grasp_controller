"""Resolve V1.15 requests against evidence from the current image."""
from functools import lru_cache
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageOps

from grasp_medicine import MEDICINES, medicine_by_id
from medicine_match import normalise_text
from train_vla_v115_language import ENDINGS, SOUNDS, features
from vla_text_grounding import (Grounding, POSITION, box_center, box_overlap, encloses,
                                pick_box, read_visible_text, rectangles, validate_instruction)

COLOR = re.compile(r"([红蓝绿黄白黑紫粉橙])色")
GAP = re.compile(r"什么|啥|某某|[?？*]+")
PREFIX = re.compile(r"([一-鿿]{1,12})(?:开头|打头)")
ACTION = re.compile(r"抓取|夹取|帮我|抓|夹|拿起|拿|取出|取走|取一下")
FILLER = re.compile(r"^(?:请你|请|把|那个|那盒|那款|一盒|左边|右边|左侧|右侧|最左|最右|的)+")
TAIL = re.compile(r"(?:拿过来|拿来|过来|起来|给我|一下|吧|谢谢|。|！|!|，|,)+$")
RIGHT = {"最右", "右边", "右侧", "rightmost", "on the right"}


@lru_cache(maxsize=1)
def load_model():
    path = Path(__file__).with_name("vla_v115_language_model.json")
    return json.loads(path.read_text(encoding="utf-8"))["classes"]


def requested_names(text):
    """Return a set of catalog IDs, or None for a description without a name."""
    exact = {key for key, name, *_ in MEDICINES if normalise_text(name) in text}
    if exact:
        return exact
    colorless = COLOR.sub("", text)
    phrase = ACTION.split(colorless)[-1]
    phrase = TAIL.sub("", FILLER.sub("", phrase)).strip()
    if phrase in ("", *ENDINGS):
        return None
    prefix = PREFIX.fullmatch(phrase.split("的")[0])
    if prefix:
        ending = next((s for s in ENDINGS[:2] if phrase.endswith(s)), "")
        return {key for key, name, *_ in MEDICINES if name.startswith(prefix[1]) and name.endswith(ending)}
    if not GAP.search(phrase):
        return set()
    parts = [part.translate(SOUNDS) for part in GAP.split(phrase) if part]
    if len(parts) < 2 or len("".join(parts)) < 3:
        return set()
    pattern = ".*".join(re.escape(part.translate(SOUNDS)) for part in GAP.split(phrase))
    query = set().union(*(features(part) for part in parts))
    model = load_model()
    return {key for key, name, *_ in MEDICINES
            if re.fullmatch(pattern, name.translate(SOUNDS))
            and query <= model[key]["features"].keys()}


def color_fraction(hsv, box, color):
    x, y, x2, y2 = map(int, box)
    dx, dy = int((x2-x)*.13), int((y2-y)*.13)
    crop = hsv[max(0,y+dy):max(0,y2-dy), max(0,x+dx):max(0,x2-dx)]
    if crop.size == 0:
        return 0.
    hue, saturation, value = np.moveaxis(crop, -1, 0)
    if color == "白":
        return float(((saturation < 42) & (value > 170)).mean())
    if color == "黑":
        return float((value < 62).mean())
    low, high = {"红": (170,12), "蓝": (93,130), "绿": (35,90), "黄": (24,35),
                 "紫": (130,155), "粉": (155,170), "橙": (12,24)}[color]
    mask = ((hue >= low) | (hue < high)) if low > high else ((hue >= low) & (hue < high))
    return float((mask & (saturation >= 55) & (value >= 55)).mean())


def resolve(instruction, image, lines, boxes, outlines):
    text = normalise_text(validate_instruction(instruction))
    colors = set(COLOR.findall(text))
    names = requested_names(text)
    if names == set() and not GAP.search(text) and not PREFIX.search(text) and not colors:
        box, evidence = pick_box(instruction, lines, boxes, outlines)
        return box, evidence, None, {}
    if names == set():
        raise ValueError("药名线索无法匹配现有药品，请补充药名")
    if names is None and not colors:
        raise ValueError("请提供药名片段或盒面颜色")
    hsv = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2HSV) if colors else None
    filtered = []
    for key, name, *_ in MEDICINES:
        if names is not None and key not in names:
            continue
        for row in lines:
            seen = normalise_text(row["text"])
            if row["confidence"] < .80 or not (seen == name or
                       (len(seen) >= 5 and len(name)-len(seen) <= 1 and seen in name)):
                continue
            options = [b for b in boxes if encloses(b, row["polygon"])]
            if not options:
                options = [b for b in outlines if encloses(b, row["polygon"])]
            if not options:
                continue
            box = min(options, key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
            color_scores = {color: color_fraction(hsv, box, color) for color in colors}
            if any(score < .12 for score in color_scores.values()):
                continue
            overlaps = [previous for previous in filtered if box_overlap(box, previous[0]) > .35]
            if any(previous[2] != key for previous in overlaps):
                raise ValueError("同一候选框内有不同药名，请分开药盒后再拍")
            if overlaps:
                continue
            filtered.append((box, row, key, color_scores))
    side = POSITION.search(text)
    if side and filtered:
        right = side.group().casefold() in RIGHT
        filtered.sort(key=lambda row: box_center(row[0])[0], reverse=right)
        if len(filtered) > 1 and abs(box_center(filtered[0][0])[0]-box_center(filtered[1][0])[0]) < 25:
            raise ValueError("两盒的左右位置过近，请补充药名")
        if not side.group().startswith("最"):
            center = box_center(filtered[0][0])[0]
            if (right and center <= image.width / 2) or (not right and center >= image.width / 2):
                raise ValueError("匹配药盒的位置与指令不符")
        filtered = filtered[:1]
    if len(filtered) != 1:
        raise ValueError("没有确认唯一符合指令的药盒，请补充药名、颜色或位置")
    box, _, chosen, _ = filtered[0]
    for key, name, *_ in MEDICINES:
        if key != chosen and any(
            row["confidence"] >= .80 and normalise_text(row["text"]) == name
            and encloses(box, row["polygon"]) for row in lines
        ):
            raise ValueError("选中的框内出现另一种药名，请分开药盒后再拍")
    return filtered[0]


class Grounding115(Grounding):
    def select(self, image_path, instruction, proposals=()):
        with Image.open(image_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        boxes = [list(b) for b in proposals if len(b) == 4 and all(math.isfinite(x) for x in b)
                 and b[0] < b[2] and b[1] < b[3]]
        outlines = rectangles(image)
        lines = list(read_visible_text(self.engine, image, (0, 90, 270, 180)))
        box, row, key, colors = resolve(instruction, image, lines, boxes, outlines)
        return {"box": [float(x) for x in box], "text": row["text"], "text_confidence": row["confidence"],
                "text_polygon": row["polygon"], "profile_id": key, "color_fraction": colors,
                "method": "v115_language_and_visual_evidence"}
