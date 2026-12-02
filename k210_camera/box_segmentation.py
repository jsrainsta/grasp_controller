"""Optional PC segmentation. GRASP_YOLO_PYTHON selects the inference interpreter."""
import atexit
import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from medicine_match import name_matches

WORKSPACE = Path(__file__).resolve().parents[1]
_executor = None
_worker = None
_worker_key = None
_worker_ready = False


def close_worker():
    global _worker, _worker_ready
    if _worker is not None:
        if _worker.poll() is None:
            _worker.kill()
        _worker.wait()
        _worker.stdin.close()
        _worker.stdout.close()
        _worker = None
        _worker_ready = False


atexit.register(close_worker)


def image_masks(path):
    interpreter = os.environ.get("GRASP_YOLO_PYTHON")
    if not interpreter:
        return None
    path = Path(path).resolve()
    packet = _predict(interpreter, str(path), path.stat().st_mtime_ns, "segment")
    return [cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), 0)
            for encoded in packet["masks"]]


def image_detections(path, model_path=None):
    interpreter = os.environ.get("GRASP_YOLO_PYTHON", sys.executable)
    path = Path(path).resolve()
    return _predict(interpreter, str(path), path.stat().st_mtime_ns, "detect", model_path)["detections"]


def optional_image_masks(path):
    if path is None:
        return None
    try:
        return image_masks(path)
    except (OSError, RuntimeError, ValueError) as error:
        print(f'YOLO 辅助识别不可用：{error}', file=sys.stderr)
        return None


def start_worker(interpreter, task, model_path=None):
    global _worker, _worker_key
    if _worker_key != (interpreter, task, model_path):
        close_worker()
    if _worker is None:
        command=[interpreter, "-u", "-X", "utf8", __file__, "--worker", task]
        if model_path: command.extend(['--model',str(model_path)])
        _worker = subprocess.Popen(command,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   text=True, encoding="utf-8")
        _worker_key = (interpreter, task, model_path)


def preload_detector():
    """Start model loading in a child process while the camera runs."""
    start_worker(os.environ.get("GRASP_YOLO_PYTHON", sys.executable), "detect")


def read_packet(timeout):
    line = _executor.submit(_worker.stdout.readline).result(timeout=timeout)
    if not line:
        raise RuntimeError("YOLO 子进程退出，未返回结果")
    return json.loads(line)


@lru_cache(maxsize=8)
def _predict(interpreter, path, modified, task, model_path=None):
    global _executor, _worker_ready
    start_worker(interpreter, task, model_path)
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=1)
    try:
        if not _worker_ready:
            wait_start = time.perf_counter()
            ready = read_packet(45)
            if ready.get("status") != "ready":
                raise RuntimeError(ready.get("error", "YOLO 未返回就绪信号"))
            _worker_ready = True
            if task == "detect":
                print(f"YOLO 加载与预热 {ready['startup_s']:.2f} 秒，首图就绪后等待模型 "
                      f"{time.perf_counter()-wait_start:.2f} 秒。", flush=True)
        _worker.stdin.write(json.dumps(path) + "\n")
        _worker.stdin.flush()
        packet = read_packet(45)
    except Exception as error:
        close_worker()
        raise RuntimeError("YOLO worker unavailable: " + str(error)) from error
    if "error" in packet:
        raise RuntimeError(packet["error"])
    return packet


def polygon_mask(shape, polygon):
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 255)
    return mask


def coverage(mask, region):
    return np.count_nonzero(mask & region) / max(1, np.count_nonzero(region))


def match_region(masks, region, minimum):
    matches = [mask for mask in masks if coverage(mask, region) >= minimum]
    return matches[0] if len(matches) == 1 else None


def overview_mask(masks, shape, ocr):
    matched = set()
    for line in ocr.get("lines", []):
        if name_matches(line.get("text", ""), "阿昔洛韦乳膏") and line.get("confidence", 0) >= .8:
            region = polygon_mask(shape, line["polygon"])
            matched.update(i for i, mask in enumerate(masks) if coverage(mask, region) >= .85)
    return masks[matched.pop()] if len(matched) == 1 else None


def serve(*, self_check=False, task="segment", model_path=None):
    # Keep the protocol stream separate from Ultralytics startup messages.
    protocol = sys.stdout
    sys.stdout = sys.stderr
    started = time.perf_counter()
    libs = WORKSPACE / "yolo/board_seg/work/libs"
    if libs.is_dir():
        sys.path.insert(0, str(libs))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    config = TemporaryDirectory(prefix="grasp_yolo_")
    os.environ.setdefault("YOLO_CONFIG_DIR", config.name)
    os.environ["YOLO_OFFLINE"] = "true"
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(min(6, torch.get_num_threads()))
    detecting = task == "detect"
    model = YOLO(str(model_path or WORKSPACE / ("yolo/exp_v5_detect.pt" if detecting else "yolo/expv4s.pt")))
    if detecting:
        from grasp_medicine import MEDICINES
        if any(model.names.get(i) != row[1] for i, row in enumerate(MEDICINES)):
            raise ValueError("检测权重类别与药盒配置不一致")
        if model_path and model.names.get(3,'').replace('挫','唑')!='奥美拉唑肠溶胶囊':
            raise ValueError('指定的新权重第3类不是奥美拉唑药瓶')
    options = (dict(imgsz=640 if model_path else 416, conf=.25) if detecting
               else dict(imgsz=640, conf=.65, retina_masks=True))
    if self_check or detecting:
        model.predict(np.zeros((480, 640, 3), np.uint8), **options, device="cpu", verbose=False)
    if self_check:
        return
    print(json.dumps({"status":"ready","startup_s":time.perf_counter()-started}),
          file=protocol, flush=True)
    for line in sys.stdin:
        try:
            image = cv2.imdecode(np.fromfile(json.loads(line), dtype=np.uint8), cv2.IMREAD_COLOR)
            result = model.predict(image, **options, device="cpu", verbose=False)[0]
            if detecting:
                packet = {"detections":[{"class_id":int(box.cls.item()), "confidence":box.conf.item(),
                                          "xyxy":box.xyxy[0].tolist()} for box in result.boxes]}
            else:
                masks = [] if result.masks is None else result.masks.data.cpu().numpy()
                packet = {"masks": [base64.b64encode(cv2.imencode(".png", (mask > .5).astype(np.uint8)*255)[1]).decode("ascii")
                                    for mask in masks]}
        except Exception as error:
            packet = {"error": str(error)}
        print(json.dumps(packet), file=protocol, flush=True)


if __name__ == "__main__":
    protocol = sys.stdout
    try:
        model_path=sys.argv[sys.argv.index('--model')+1] if '--model' in sys.argv else None
        serve(self_check="--self-check" in sys.argv, task="detect" if "detect" in sys.argv else "segment",model_path=model_path)
    except Exception as error:
        if "--worker" in sys.argv:
            print(json.dumps({"error":str(error)}), file=protocol, flush=True)
        raise
