"""Text-directed first-frame grounding with OCR evidence."""
import math
import re

import cv2
import numpy as np
from PIL import Image, ImageOps

from medicine_match import normalise_text
from ocr_photo import text_lines


# Negative and multi-action requests require explicit handling before motion.
UNSUPPORTED = re.compile(r"不要|别抓|别夹|别拿|不抓|不夹|不拿|禁止|暂停|停止|取消|放下|松开|打开夹爪|都抓|依次|先.{0,30}再|或者|一起|同时|是否|能不能|会不会|为什么|怎么|如何|多少钱|\band then\b|\bdo not\b|\bdon.t\b|\brelease\b|\bput down\b", re.I)
GRASP = re.compile(r"抓|夹|拿|取出|取走|取一下|\b(?:pick up|grasp|grab|take)\b", re.I)
POSITION = re.compile(r"最左|左边|左侧|最右|右边|右侧|leftmost|rightmost|on the left|on the right", re.I)


def validate_instruction(instruction):
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 300:
        raise ValueError("请输入一条不超过 300 字的取物指令")
    if UNSUPPORTED.search(instruction):
        raise ValueError("当前执行入口只处理一次正向抓取请求")
    if not GRASP.search(instruction):
        raise ValueError("请说明要抓取哪个物体")
    sides = {"right" if p.casefold() in ("最右", "右边", "右侧", "rightmost", "on the right") else "left"
             for p in POSITION.findall(instruction)}
    if len(sides) > 1:
        raise ValueError("取物指令同时给出了左右位置")
    return instruction.strip()


def box_center(box):
    return (np.asarray(box[:2]) + box[2:]) / 2


def encloses(box, polygon):
    points = np.asarray(polygon)
    return bool(np.all(points >= np.asarray(box[:2]) - 4)
                and np.all(points <= np.asarray(box[2:]) + 4))


def box_overlap(left, right):
    left, right = np.asarray(left), np.asarray(right)
    overlap = np.maximum(np.minimum(left[2:], right[2:]) - np.maximum(left[:2], right[:2]), 0).prod()
    return float(overlap / max(np.prod(left[2:] - left[:2]) + np.prod(right[2:] - right[:2]) - overlap, 1))


def read_visible_text(engine, image, angles):
    width, height = image.size
    for angle in angles:
        for row in text_lines(engine(image.rotate(angle, expand=True) if angle else image)):
            polygon = []
            for x, y in row["polygon"]:
                if angle == 90:
                    x, y = width - 1 - y, x
                elif angle == 270:
                    x, y = y, height - 1 - x
                elif angle == 180:
                    x, y = width - 1 - x, height - 1 - y
                polygon.append([x, y])
            yield {**row, "polygon": polygon}


def rectangles(image):
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 130)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (w >= 38 and h >= 38 and .012 <= w*h/(width*height) <= .72):
            continue
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        if min(rw, rh) < 20 or max(rw, rh) / min(rw, rh) > 5.5:
            continue
        area = cv2.contourArea(contour)
        if area < .48 * rw * rh:
            continue
        box = [x, y, x+w, y+h]
        if all(box_overlap(box, current) <= .82 for current in boxes):
            boxes.append(box)
    return boxes


def match_text(instruction, lines):
    request = normalise_text(instruction)
    matches = []
    for row in lines:
        text = normalise_text(row["text"])
        if row["confidence"] >= .72 and len(text) >= 4 and text in request:
            if not any(previous["text"] == row["text"] and
                       np.linalg.norm(np.mean(previous["polygon"], axis=0) -
                                      np.mean(row["polygon"], axis=0)) < 40 for previous in matches):
                matches.append(row)
    return matches


def pick_box(instruction, text, candidates, outline=()):
    matches = match_text(instruction, text)
    matched_boxes = []
    for row in matches:
        options = [box for box in candidates if encloses(box, row["polygon"])]
        if not options:
            options = [box for box in outline if encloses(box, row["polygon"])]
        if options:
            # Prefer a compact box enclosing the medicine name.
            box = min(options, key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
            if all(box_overlap(box, match[0]) < .35 for match in matched_boxes):
                matched_boxes.append((box, row))
    selector = POSITION.search(instruction)
    if selector and matched_boxes:
        right = selector.group().casefold() in ("最右", "右边", "右侧", "rightmost", "on the right")
        matched_boxes.sort(key=lambda row: box_center(row[0])[0], reverse=right)
        if len(matched_boxes) > 1 and abs(box_center(matched_boxes[0][0])[0] -
                                          box_center(matched_boxes[1][0])[0]) < 25:
            raise ValueError("符合药名的候选在图中左右位置过近")
        matched_boxes = matched_boxes[:1]
    if len(matched_boxes) > 1:
        raise ValueError("照片中有多盒符合指令，请用可见药名或左右位置区分")
    if matched_boxes:
        return matched_boxes[0]
    if matches:
        raise ValueError("读到了目标文字，但没有找到包围该文字的完整盒框")
    raise ValueError("没有在照片中确认与指令匹配的药盒文字")


class Grounding:
    def __init__(self):
        from ocr_photo import OCRRunner
        self.engine = OCRRunner()._get_engine()

    def select(self, image_path, instruction, proposals=()):
        request = validate_instruction(instruction)
        with Image.open(image_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        boxes = [list(box) for box in proposals
                 if len(box) == 4 and all(math.isfinite(x) for x in box)]
        contours = rectangles(image)
        lines = list(read_visible_text(self.engine, image, (0, 90, 270, 180)))
        box, evidence = pick_box(request, lines, boxes, contours)
        return {"box": [float(x) for x in box], "text": evidence["text"],
                "text_confidence": evidence["confidence"], "text_polygon": evidence["polygon"],
                "proposal_count": len(boxes), "outline_count": len(contours),
                "method": "ocr_and_box_proposals"}
