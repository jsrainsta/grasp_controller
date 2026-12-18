"""Opt-in V1.1 grasp sequence with live board registration by default."""
from datetime import datetime
import json
import math
import sys
from pathlib import Path
import time
from types import SimpleNamespace
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, build_opener

import numpy as np

from collect_grasp_reference import read_arm
from fit_grasp_handeye import robot_frame
from grasp_medicine import MEDICINES, loaded_jaw_band, medicine, medicine_by_id
from grasp_motion_profile import load_motion_profile, pitch_in_profile
from grasp_start_state import require_start_state
from jpeg_integrity import check_jpeg
from medicine_match import normalise_text
from sample_grasp_handeye import call, nominal_model
from tcp_pose_planner import choose_step, plan_step
from verify_same_box_grasp import stable_hold_feedback, stable_loaded
from vision_task import VisionTaskSession
from vla_near_policy import NearPolicy
from vla_text_grounding import Grounding, POSITION, encloses, validate_instruction
from vla_versions import BOX_DIR, HOVER_DIR, LANGUAGE_DIR, LANGUAGE_VERSIONS, V12_BOX_VERSIONS, WORKER_VERSIONS
from vla_versions import BOARD_VERSIONS, NEAR_DIR


ROOT = Path(__file__).resolve().parent


class VersionedWorker(NearPolicy):
    def __init__(self, config):
        import os
        from queue import Queue
        root = Path(os.getenv("GRASP_VLA_ROOT", r"E:\medicine_vla"))
        first = Path(os.getenv("GRASP_VLA11_MODEL", str(root / "training/V1.1_first_frame_20261210_run2")))
        python = root / ".venv/Scripts/python.exe"
        script = ROOT.parent / "VLA/vla_v11_worker.py"
        full = root / "training/V1.0_20261210_refined"
        version = config.get("vla_version", "1.1")
        self.worker_version = WORKER_VERSIONS[version]
        required = [python, script, first / "evaluation.json", first / "hover.safetensors",
                    full / "manifest.json"]
        if version in V12_BOX_VERSIONS:
            required += [root / "training" / BOX_DIR / name
                         for name in ("evaluation.json", "box_head.safetensors")]
            required.append(script.with_name("train_first_frame_v12.py"))
        else:
            required.append(first / "target.safetensors")
        if version in LANGUAGE_VERSIONS:
            required.append(root / "training" / LANGUAGE_DIR / "language_head.safetensors")
            required.append(script.with_name("train_smolvla_language_v116.py"))
        if version == "1.4":
            required += [script.with_name(NEAR_DIR)/"near.npz",script.with_name("near_v14.py")]
        if version=="3.3":
            required.extend([root/"training"/"V3.3_20261218"/"box.safetensors",
                             script.with_name("height33.py"),script.with_name("V3.3_20261218")/"height.json"])
        if version in ("3.2","3.3"):
            required.extend([root/"training"/"V3.2_20261217"/f for f in
                             ("vision10.safetensors","vision19.safetensors","motion.json")])
            required.extend([script.with_name("policy32.py"),script.with_name("motion32.py")])
        if version in ("3.1","3.2","3.3"):
            required.extend([script.with_name("hover31.py"), root/"training/V3.1_20261217/ensemble.safetensors"])
        if version in ("3.0","3.1","3.2","3.3"):
            required += [root/"training"/"V3.0_20261217"/(n+".safetensors") for n in ("vision","near","features","hover")]
            required += [script.with_name(n) for n in ("cap30.py","bottle30.py")]
            required.extend([ROOT/"vla_bottle30.py", ROOT/"bottle_omeprazole.json"])
            version="2.41"
        if version in ("2.4","2.41","3.0","3.1","3.2","3.3"):
            required.extend([script.with_name("observe24.py"),script.with_name("measure_support.py")])
            required.append(root/"training"/"V2.4_20261215"/"active.safetensors")
            if version=="2.41":
                required += [root/"training"/"V2.41_20261216"/n for n in ("candidate_d.safetensors","active_motion.json")]
            else:
                required.append(root/"training"/"V2.4_20261215"/"active_motion.json")
        if version in ("2.31","2.4","2.41","3.0","3.1","3.2","3.3"):
            required.append(root/"training"/"V2.31_20261215"/"mix.safetensors")
        if version in ("2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"):
            required.append(script.with_name("policy23.py"))
            required += [root/"training"/"V2.3_20261215"/n for n in ("box.safetensors","close.safetensors","closure.json")]
        if version in ("2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"):
            required += [root/"training"/"V2.2_20261215_native"/n for n in ("expert.safetensors","head.safetensors")]
            required += [script.with_name("native22.py")]
        if version in ("2.1-direct","2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"):
            required += [root/"training"/"V2.0_20261212"/name for name in ("expert2.safetensors","adapter.safetensors")]
            required += [script.with_name("direct21.py"),script.with_name("v20_policy.py")]
        if version in ("2.1","2.1-direct","2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"):
            required += [root/"training"/"V2.1_20261214"/name for name in ("guard.pt","guard.npz","vision.npz")]
            required += [script.with_name("V2.1_20261214")/name for name in ("pose.json","overview.json")]
            required += [script.with_name(name+"21.py") for name in
                         ("boardless","hover","fit_hover","search","edge","features","near","policy","verify","hold")]
        if version == "2.0":
            required += [script.with_name("v20_policy.py"),script.with_name("near_v14.py")]
            required += [root/"training"/"V2.0_20261212"/name for name in
                         ("expert2.safetensors","adapter.safetensors","local.safetensors","distance.npz")]
        if version in BOARD_VERSIONS:
            required.append(script.with_name(HOVER_DIR) / "hover_calibration.json")
            required.append(script.with_name("train_hover_v13.py"))
        required += [full / f"{name}.safetensors" for name in ("fine_stage", "lift", "verify")]
        near = root / "models/latest/smolvla-medarm"
        required += [near / name for name in ("config.json", "model.safetensors",
                     "selected.json", "policy_preprocessor.json", "policy_postprocessor.json")]
        for path in required:
            if not path.is_file():
                raise ValueError(f"缺少 VLA {version} 文件 {path}")
        self.args = [str(python), "-B", "-X", "utf8", str(script), str(root), str(first),
                     "--version", self.worker_version]
        self.env = {**os.environ, "HF_HOME": str(root / "hf-cache"), "HF_HUB_OFFLINE": "1",
                    "TEMP": str(root / "tmp"), "TMP": str(root / "tmp")}
        self.process = None
        self.lines = Queue()
        self.ready = False
        self.load_wait_seconds = 0.
        self.load_seconds = 0.

    def query(self, stage, **values):
        if not self.ready:
            started = time.monotonic()
            ready = self._response(120)
            if ready.get("ready") != self.worker_version:
                raise RuntimeError(f"本地 VLA 进程版本不匹配，期望 {self.worker_version}，收到 {ready.get('ready')}")
            self.load_wait_seconds = time.monotonic() - started
            self.load_seconds = ready["load_seconds"]
            self.ready = True
        self.process.stdin.write(json.dumps({"stage": stage, **values}) + "\n")
        self.process.stdin.flush()
        return self._response(120 if stage in ("near", "near_action") else 35)


    def predict(self, image, joints, target):
        index = getattr(self, "near_index", 0)
        self.near_index = index + 1
        context = self.near_context if self.worker_version in ("1.4","2.0") else {}
        reply = self.query("near_action", image=str(image), target=target, index=index, **context,
                           state=[joints[str(i)] for i in range(1, 7)])
        self.remaining_mm = reply.get("remaining_mm")
        self.action_phase = reply.get("phase")
        self.candidate = reply["candidate"]
        return vector(reply["delta_mm"], 3).tolist()


class ResidentWorker(VersionedWorker):
    def __init__(self, port, version="1.1"):
        self.url = f"http://127.0.0.1:{port}"
        self.version = version
        self.worker_version = WORKER_VERSIONS[version]
        self.opener = build_opener(ProxyHandler({}))
        self.load_seconds = 0.
        self.load_wait_seconds = 0.

    def request(self, path, timeout, payload=None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(self.url + path, data=body, headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                detail = json.load(error).get("error", str(error))
            raise RuntimeError(f"VLA 常驻服务返回错误：{detail}") from error
        except (URLError, TimeoutError, OSError, ValueError) as error:
            raise RuntimeError(f"VLA 常驻服务 {self.url} 未应答，请确认终端 A 已显示 READY") from error

    def start(self):
        for attempt in range(4 if self.version in ("3.2","3.3") else 1):
            try:
                ready = self.request("/ready", 5)
                break
            except RuntimeError as exc:
                if self.version not in ("3.2","3.3") or attempt==3 or "未应答" not in str(exc):
                    raise
                print("等待 VLA 服务就绪，仅重查 /ready",flush=True)
                time.sleep(2)
        versions = ready.get("versions", [ready.get("ready")])
        if self.worker_version in ("2.1-direct","2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3") and self.worker_version not in versions:
            raise RuntimeError(f"请在服务终端单独启动 --version {self.worker_version}，原版服务不支持该实验")
        if self.worker_version not in versions:
            raise RuntimeError(f"{self.url} 的 VLA 服务版本不匹配，期望 {self.worker_version}，当前支持 {versions}。"
                               "请在服务终端按 Ctrl+C，再用原启动命令重启，省略 --version 以支持全部版本")
        if self.worker_version == "1.2" and "versions" not in ready:
            raise RuntimeError("VLA 1.2 常驻服务仍为旧版，请用新版脚本重启服务")
        print(f"已连接 VLA {self.version} 常驻服务 {self.url}", flush=True)

    def query(self, stage, **values):
        return self.request("/infer", 120 if stage in ("near", "near_action") else 35,
                            {"stage": stage, **values, "version": self.worker_version})

    def close(self):
        # The service belongs to the other terminal, outside this trial.
        pass


def supported_profile(selection, instruction):
    text = normalise_text(selection["text"])
    request = normalise_text(instruction)
    matches = [name for _, name, _, _ in MEDICINES
               if normalise_text(name) in request
               and (text == normalise_text(name) or
                    (len(text) >= 5 and len(normalise_text(name)) - len(text) <= 1
                     and text in normalise_text(name)))]
    return medicine(matches[0]) if len(matches) == 1 else None


def v12_fragment_profile(selection, proposals, instruction):
    """Allow a longer truncation when the selected model box confirms the name."""
    text = normalise_text(selection["text"])
    if len(text) < 4 or selection["text_confidence"] < .90:
        return None
    matches = [(key, name) for key, name, *_ in MEDICINES if text in normalise_text(name)]
    if len(matches) != 1:
        return None
    key, name = matches[0]
    requested = {item for item, label, *_ in MEDICINES
                 if normalise_text(label) in normalise_text(instruction)}
    if requested != {key}:
        return None
    box = selection["box"]
    matching_ids = {item["profile_id"] for item in proposals if item["box"] == box}
    if matching_ids == {key} and encloses(box, selection["text_polygon"]):
        return medicine(name)
    return None


def retry_label(engine, image, request, proposals):
    from PIL import Image
    from vla_text_grounding import read_visible_text, pick_box
    with Image.open(image) as raw:
        rgb = raw.convert("RGB")
    lines, boxes = [], []
    for item in proposals:
        box = item["box"]
        x, y, u, v = box
        crop = (max(0, int(x)-15), max(0, int(y)-48),
                min(rgb.width, int(u)+15), min(rgb.height, int(v)+48))
        if crop[2]<=crop[0] or crop[3]<=crop[1]:
            continue
        patch = rgb.crop(crop)
        patch = patch.resize((patch.width*2, patch.height*2))
        for row in read_visible_text(engine, patch, (90,270,0,180)):
            polygon = np.array(row["polygon"])/2 + crop[:2]
            if encloses(box, [polygon.mean(0)]):
                lines.append(dict(row, polygon=polygon.tolist()))
        boxes.append(crop)
    box, row = pick_box(request, lines, boxes)
    return dict(box=list(box), text=row["text"], text_confidence=row["confidence"],
                text_polygon=row["polygon"], method="enlarged_label")


def clipped_at_top(image, box):
    """Check both sides of the selected package near the image boundary."""
    import cv2
    left, y, right, bottom = box
    width = right-left
    if width < 30 or y > 0.18*(bottom-y):
        return False
    gray = cv2.imdecode(np.fromfile(image, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (480,640):
        return False
    # Look for sustained vertical contrast, independent of package colour.
    edge = np.abs(cv2.Sobel(gray[:34], cv2.CV_32F, 1, 0))
    strength = np.minimum(np.median(edge[2:14],axis=0),np.median(edge[14:28],axis=0))
    xs = np.flatnonzero(strength >= 45)
    a = xs[np.abs(xs-left) < width*.22]
    b = xs[np.abs(xs-right) < width*.30]
    return bool(np.any(b[:,None]-a > .65*width))


def check_support(z):
    if type(z) not in (int, float) or not math.isfinite(z) or not -40 <= z <= 25:
        raise ValueError("VLA 1.1 路径计算需要本轮支撑面在机械臂底座坐标里的 Z（cm），请用 --vla-support-z-cm 填写实测值")
    return float(z)


def vector(values, size):
    data = np.asarray(values, dtype=float)
    if data.shape != (size,) or not np.isfinite(data).all():
        raise ValueError("VLA 输出缺少有限的动作或位置坐标")
    return data


def servo_values(state):
    return [state["joint_median"][str(i)] for i in range(1, 7)]


class NoHoverPath(ValueError):
    pass


class Trial:
    def __init__(self, config, output, instruction, *, preview, worker_factory=VersionedWorker,
                 reader=read_arm, sender=call):
        self.config, self.output = config, output
        self.arm_url = config["arm_url"]
        self.reader, self.sender = reader, sender
        self.preview = preview
        self.instruction = validate_instruction(instruction)
        self.version = config.get("vla_version", "1.1")
        self.raw = config.get("vla_raw", False)
        self.boardless21 = self.version in ("2.1","2.1-direct","2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3")
        self.use_board = not self.boardless21 and not config.get("vla_no_board", False)
        if self.version=="2.1" and self.raw:
            self.version="2.1-direct"
            config=dict(config,vla_version=self.version)
        if self.version in BOARD_VERSIONS and not self.use_board:
            raise ValueError(f"VLA {self.version} 的预接近校正需要现场标定板")
        self.support = config.get("vla_support_z_cm")
        self.box_top = None
        if config.get("auto_stow") or config.get("close_only"):
            raise ValueError("VLA 1.1 单轮试验需要独立的试提验收流程")
        if not preview and not self.use_board:
            self.support = check_support(self.support)
        self.visual_level = self.version in ("2.4","2.41","3.0","3.1","3.2","3.3")
        self.reference_z = self.support
        if self.visual_level:
            self.support = None
        self.report = {"vla_version": self.version, "instruction": self.instruction, "grasp_confirmed": False,
                       "vla_raw": self.raw,
                       "status": "starting", "hardware_motion_sent": False, "observations": [],
                       "live_board": self.use_board,
                       "commands": [], "report_path": str(output)}
        self.motion_path = config.get("motion_profile")
        self.motion = load_motion_profile(config.get("motion_profile"))
        self.model = nominal_model()
        self.offset = json.loads((ROOT / "calibration_boards/grasp_tcp_hover_candidate_20261105.json")
                                 .read_text(encoding="utf-8"))["offset_tool_cm"]
        self.up = np.array([0., 0., 1.])
        port = config.get("vla_server_port")
        self.worker = ResidentWorker(port, self.version) if port is not None else worker_factory(config)

    def save(self):
        self.output.write_text(json.dumps(self.report, ensure_ascii=False, indent=2, allow_nan=False),
                               encoding="utf-8")

    def read(self):
        return self.reader(self.arm_url)

    def pose(self, joints):
        frame = robot_frame(joints, self.model, "pitch_tool")
        point = frame[:3, 3] + frame[:3, :3] @ self.offset
        pitch = math.degrees(math.atan2(frame[2, 0], frame[2, 2]))
        return point, pitch

    def log_tcp(self, record, state):
        if self.use_board or self.support is None:
            return
        point, pitch = self.pose(state["joint_median"])
        xyz = np.asarray(point)*10
        height = float(xyz[2]-10*self.support)
        record["tcp_estimate"] = dict(base_xyz_mm=xyz.tolist(), support_z_mm=10*self.support,
                                      height_mm=height, pitch_deg=float(pitch))

    def print_visual_step(self, frame, index, region):
        estimate = frame.get("tcp_estimate")
        if estimate is None:
            return
        height = estimate["height_mm"]/10
        z = height-region["tcp_height_target_cm"]
        xy = [None,None] if self.box_top is None else (
            self.box_top[:2]-np.asarray(estimate["base_xyz_mm"][:2])/10).tolist()
        estimate["target_error_cm"] = [*xy,z]
        estimate["target_height_cm"] = region["tcp_height_target_cm"]
        values = ", ".join("未知" if v is None else f"{v:.2f}" for v in (*xy,z))
        print(f"视觉步 {index} TCP距支撑面cm： {height:.2f} 目标误差估算cm： [{values}]",
              file=sys.stderr,flush=True)

    def observe(self, camera, stage):
        self.report["stage"] = stage
        self.save()
        for attempt in range(2 if stage == "near" else 1):
            packet, after = self.capture_observation(camera, stage)
            before = packet["before"]
            changes = [y-x for x,y in zip(servo_values(before),servo_values(after))]
            reason = None
            if max(map(abs,changes)) > 3:
                reason = f"曝光期间关节反馈发生变化，1至6号分别变化 {changes}，允许 ±3"
            elif (self.use_board or self.boardless21) and any(
                    any(v > 6 for v in reading["joint_span"].values()) or
                    any(v > 2 for v in reading["joint_mad"].values())
                    for reading in (before, after)):
                reason = "拍照前后关节读数不稳定"
            if reason is None:
                self.log_tcp(packet, after)
                self.report["observations"].append(packet)
                self.save()
                return packet, after
            self.report.setdefault("rejected_observations", []).append(dict(packet,reason=reason))
            self.save()
            if stage != "near" or attempt:
                raise ValueError(reason)
            print(reason + "，等待稳定后补拍一次", flush=True)
            time.sleep(.35)

    def capture_observation(self, camera, stage):
        before = self.read()
        photo = camera.capture(f"vla11_{uuid.uuid4().hex}")
        if photo.get("status") != "captured":
            raise ValueError(photo.get("error") or "没有收到相机照片")
        image = Path(photo["image_path"])
        integrity = check_jpeg(image)
        after = self.read()
        if not integrity["valid"]:
            raise ValueError("JPEG 校验失败 " + str(integrity))
        packet = {"stage": stage, "image": str(image), "state": servo_values(after),
                  "before": before, "after": after, "integrity": integrity}
        return packet, after

    def limits(self, state):
        return {r["id"]: (r["min"], r["max"]) for r in state["status"]["data"]["servo_limits"]}

    def move(self, targets, state, purpose, tolerance=10, *, smooth_duration_ms=0):
        limits = self.limits(state)
        if any(int(j) not in limits or not limits[int(j)][0] <= value <= limits[int(j)][1]
               for j, value in targets.items()):
            raise ValueError("动作目标超出实时舵机限位")
        body = {"request_id": f"vla11_{uuid.uuid4().hex}", "duration_ms": 20,
                "position_tolerance": tolerance,
                "targets": [{"id": int(j), "position": int(v)} for j, v in targets.items()]}
        if smooth_duration_ms:
            body["smooth_duration_ms"] = smooth_duration_ms
        entry = {"purpose": purpose, "request": body}
        self.report["commands"].append(entry)
        self.report["hardware_motion_sent"] = True
        self.save()
        task = self.sender(self.arm_url, "move", body)["task"]
        deadline = time.monotonic() + 24
        while task["status"] == "sent" and time.monotonic() < deadline:
            time.sleep(.25)
            task = self.sender(self.arm_url, "tasks/" + task["task_id"])
        entry["task"] = task
        self.save()
        if task["status"] != "reached":
            if task["status"] == "outcome_unknown":
                try:
                    entry["service_last_error"] = self.sender(self.arm_url, "status").get("last_error")
                except (OSError, RuntimeError, ValueError) as exc:
                    entry["status_query_error"] = str(exc)
                self.save()
            raise RuntimeError(f"{purpose} 动作结果未确认，停止后续操作。"
                               f"服务状态 {task['status']}，{task.get('message','未返回原因')}，"
                               f"任务 {task.get('task_id')}，未重发。最近通信错误 {entry.get('service_last_error')}")
        near = purpose == "near_correction"
        lift32 = purpose=="lift" and self.version in ("3.2","3.3") and not self.report.get("bottle")
        allowed = {str(j): tolerance for j in targets}
        if (near or lift32) and "5" in allowed:
            overrides = (task.get("acceptance") or {}).get("joint_position_tolerances") or {}
            fifth = overrides.get("5", tolerance)
            if type(fifth) is int and fifth >= 0:
                allowed["5"] = min(fifth, 15)
        entry["readback_checks"] = []
        for attempt in range(2 if near or lift32 else 1):
            actual = self.read()
            positions = actual["joint_median"]
            errors = {str(j): positions[str(j)]-v for j,v in targets.items()}
            entry["readback_checks"].append(dict(positions=positions,errors=errors,tolerances=allowed))
            self.log_tcp(entry["readback_checks"][-1], actual)
            self.save()
            failed = [f"{j}号目标 {positions[j]-e}，回读 {positions[j]}，偏差 {e:+}，允许 ±{allowed[j]}"
                      for j,e in errors.items() if abs(e)>allowed[j]]
            if lift32:
                rise=float((self.pose(positions)[0][2]-self.pose(state["joint_median"])[0][2])*10)
                entry["readback_checks"][-1]["rise_mm"]=rise
                self.save()
                if rise<5:
                    failed.append(f"试提回读仅上升 {rise:.2f} mm，未确认明显抬升")
                if not attempt and abs(errors.get("5",0))>tolerance and not failed:
                    print("试提 5 号偏差超过常规范围，复读确认上升",flush=True)
                    time.sleep(.35)
                    continue
            if not failed:
                return actual
            reason = "新关节回读未达到下发目标，" + "，".join(failed)
            if not (near or lift32) or attempt:
                raise RuntimeError(reason)
            print(reason + "，等待稳定后复读一次", flush=True)
            time.sleep(.35)

    def observation_path(self, state, decision):
        from approach_grasp_candidate import path_margin
        start=state["joint_median"]
        xyz,pitch=self.pose(start)
        direction=xyz.copy()
        direction[2]=0
        if np.linalg.norm(direction)<1e-6:
            raise ValueError("无法确定观察位后撤方向")
        direction/=np.linalg.norm(direction)
        # Until the box is visible, reserve the upper end of the allowed range.
        ceiling=self.reference_z+0.7 if self.visual_level else self.support
        top=np.array([0.,0.,check_support(ceiling)+max(medicine_by_id(k)["dimensions_cm"][2] for k,*_ in MEDICINES)])
        limits=self.limits(state)
        minimum=max(1.9,self.motion["pregrasp_min_top_clearance_cm"]-.6)
        change,retreat,rise=vector(decision["motion"],3)
        # A low starting pose may recover while backing away, never dip lower.
        lookup=decision.get("action")=="LOOK_UP" and change>0 and retreat>=0
        recovering=(rise>0 and (lookup or (decision.get("action")=="LOOK_DOWN" and retreat>0))
                    and float((xyz-top)@self.up)<minimum)
        gap=path_margin(start,start,self.model,top,self.up,limits,self.offset,
                        minimum-.05 if recovering else minimum)
        floor=min(gap,minimum)
        reason="关节变化超出观察范围"
        for scale in (1.,.85,.7,.55):
            try:
                plan=plan_step(self.model,start,scale*(rise*self.up-retreat*direction),
                               pitch+scale*change,self.offset,limits,gap,self.up,floor)
                if not 6<=plan["max_joint_delta"]<=min(50,self.motion["maximum_coarse_joint_delta"]):
                    continue
                end={**start,**plan["targets"]}
                path_margin(start,end,self.model,top,self.up,limits,self.offset,floor)
                if recovering:
                    if (self.pose(end)[0]-xyz)@direction >= (.05 if lookup else 0.):
                        reason="补拍前移过多或未能后撤"
                        continue
                    path_margin(end,end,self.model,top,self.up,limits,self.offset,minimum)
                return dict(scale=scale,start_clearance_cm=gap,clearance_recovery=recovering,**plan)
            except ValueError as error:
                reason=str(error)
        raise ValueError("补拍观察位规划失败，"+reason)

    def active_observation(self,camera,first,state,key):
        history=self.report["active_observation"]=[]
        for attempt in range(2):
            decision=self.worker.query("observe",image=first["image"],target=key)
            action=decision["action"]
            if (getattr(self,"version",None) in ("3.1","3.2","3.3") and action=="READY"
                    and decision["scores"].get("LOOK_UP",0)>=.1):
                proposals=self.worker.query("propose",image=first["image"])["boxes"]
                matches=[p for p in proposals if p["profile_id"]==key]
                if len(matches)==1 and clipped_at_top(first["image"],matches[0]["box"]):
                    action="LOOK_UP"
                    decision=dict(decision,action=action,model_action="READY",motion=[8,0.,2.5],
                                  reason="目标两侧轮廓延伸至画面上沿，补拍确认")
            history.append(dict(image=first["image"],target=key,**decision))
            self.save()
            print(f"V{getattr(self, 'version', '2.4')} 观察",key,action,decision["scores"],flush=True)
            if action in ("READY","NOT_FOUND"):
                # Preserve the ordinary OCR and target confirmation path.
                return first,state
            if action not in ("LOOK_UP","LOOK_DOWN"):
                raise ValueError("观察模型返回未知动作")
            if attempt:
                raise ValueError("调整视角后模型仍判断药盒出框，本轮不再移动观察位")
            if self.preview and getattr(self,"reference_z",self.support) is None:
                self.report["status"]="observation_preview"
                self.save()
                return None,None
            plan=self.observation_path(state,decision)
            history[-1]["plan"]=plan
            self.save()
            if self.preview:
                self.report["status"]="observation_preview"
                self.save()
                return None,None
            self.report["stage"]="adjust_view"
            self.move(plan["targets"],state,"adjust_view")
            if action=="LOOK_UP":
                self.report["support_before_lookup_cm"]=getattr(self,"reference_z",self.support)
                self.support=None
            first,state=self.observe(camera,"identify_again")
        raise AssertionError("unreachable")

    def accept_height(self,first,state,inferred):
        expected="cap_geometry_v1" if self.report.get("bottle") else "box_geometry_v1"
        if self.scene.get("measurement")!=expected:
            raise ValueError("常驻服务未返回独立测高结果，请重启新版 VLA 服务")
        z=check_support(inferred)
        lookup=first["stage"]=="identify_again" and "support_before_lookup_cm" in self.report
        ref=None if lookup else self.reference_z
        delta=None if ref is None else (z-ref)*10
        reliable=0 <= self.scene["cost"] <= (2.0 if self.report.get("bottle") else 1.5)
        within=None if delta is None else abs(delta)<=7.0+1e-9
        bad_edge="瓶盖轮廓不可靠" if self.report.get("bottle") else "盒边不可靠"
        status=(bad_edge if not reliable else "超出范围" if within is False
                else "采用抬头补拍高度" if lookup else "通过" if within else "无参考值")
        source="补拍" if first["stage"]=="identify_again" else "首图"
        detail=dict(source=source,measured_z_cm=round(z,5),reference_z_cm=ref,
                    deviation_mm=None if delta is None else round(delta,3),
                    absolute_deviation_mm=None if delta is None else round(abs(delta),3),
                    tolerance_mm=None if lookup else 7.0,status=status)
        self.report["height_measurement"]=detail
        self.report.update(measured_support_cm=z,support_delta_mm=delta,
                           support_source=first["stage"],support_image=first["image"])
        self.save()
        comparison=("抬头后不比较初始参考高度" if lookup else "无参考值，无法计算偏差" if ref is None else
                    f"参考 Z {ref:.3f} cm，偏差 {delta:+.2f} mm，绝对偏差 {abs(delta):.2f} mm，允许 ±7 mm")
        print(f"[{source}测高] 台面 Z {z:.3f} cm，{comparison}，{status}",flush=True)
        if not reliable:
            raise ValueError("无板首图"+bad_edge)
        if ref is None and not lookup:
            if not self.preview:
                raise ValueError("执行前需要台面参考高度")
            self.report["estimated_support_only"]=True
        elif within is False:
            raise ValueError(f"视觉测高与参考相差 {delta:+.2f} mm，超出 ±7 mm，停止预接近")
        self.support=z
        self.report["support_z_cm"]=z
        self.log_tcp(first,state)
        self.save()

    def log_hover_readback(self,state):
        pos,pitch=self.pose(state["joint_median"])
        error=pos*10-np.array(self.report["hover_execution_xyz_cm"])*10
        self.report["hover_readback31"]=dict(xyz_mm=(pos*10).tolist(),pitch_deg=float(pitch),
                                              minus_planned_mm=error.tolist())
        self.save()
        print("预接近回读推算 XYZ(mm)",np.round(pos*10,2).tolist(),"减规划值",error.round(2).tolist(),flush=True)

    def hover_paths(self, goal, state, target):
        try:
            return self._hover_at(goal, state, target)
        except NoHoverPath:
            if self.version not in ("3.1","3.2","3.3") or self.box_top is None:
                raise
        # Search along the measured long axis only. Keep the same height and lateral aim.
        axis = vector(self.scene["axis"], 3)
        if abs(axis[2]) > .001 or abs(np.linalg.norm(axis)-1) > .001:
            raise ValueError("药盒长轴无效，无法调整悬停点")
        limit = self.motion["grasp_region"]["along_length_cm"] * 10
        for mm in (1, 2, 3, 4, 5):
            offset = -math.copysign(mm, goal[:3] @ axis)
            candidate = np.array(goal, dtype=float)
            candidate[:3] += offset * axis
            if abs((candidate[:3]-10*self.box_top) @ axis) > limit:
                continue
            try:
                path = self._hover_at(candidate, state, target)
            except NoHoverPath:
                continue
            self.report["hover_axis_adjustment_mm"] = offset
            print(f"原悬停点无解，沿盒长轴调整 {offset:+.1f} mm，已复核路径", flush=True)
            return path
        self.report["hover_execution_xyz_cm"] = None
        raise NoHoverPath("VLA 悬停点及沿盒长轴向内 5 mm 范围均无可用路径")

    def _hover_at(self, goal, state, target):
        from approach_grasp_candidate import path_margin
        from plan_fixed_box_grasp import ik

        start = state["joint_median"]
        xyz = goal[:3] / 10
        height = target["dimensions_cm"][2]
        top = self.box_top if self.box_top is not None else np.array([0., 0., self.support + height])
        clearance = self.motion["pregrasp_min_top_clearance_cm"]
        raise_cm = max(0., clearance + .15 - float((xyz - top) @ self.up))
        xyz += raise_cm * self.up
        self.report["hover_execution_xyz_cm"] = xyz.tolist()
        self.report["hover_clearance_raise_cm"] = raise_cm
        profiles = [self.motion]
        if self.config.get("fallback_motion_profile"):
            profiles.append(load_motion_profile(self.config["fallback_motion_profile"]))
        limits = self.limits(state)
        current, current_pitch = self.pose(start)
        current_gap = float((current - top) @ self.up)
        recovery = None
        if current_gap < clearance:
            if current_gap < clearance - 1.1:
                raise ValueError("起始名义净空低于现有高台面抬升范围")
            for angle in (0, 1, 2, 3, 4):
                try:
                    recovery = plan_step(self.model, start, self.up * (clearance-current_gap+.45),
                                         current_pitch+angle, self.offset, limits, current_gap,
                                         self.up, current_gap)
                except ValueError:
                    continue
                break
            if recovery is None:
                raise ValueError("从当前位姿无法规划原地抬升")
            start = {**start, **recovery["targets"]}
        for profile in profiles:
            low, high = profile["nominal_pitch_range_deg"]
            pitches = sorted(set(range(math.ceil(low), math.floor(high)+1)) | {
                float(np.clip(goal[3], low, high))}, key=lambda angle: abs(angle-goal[3]))
            for pitch in pitches:
                theta = math.radians(pitch)
                tool = xyz.copy()
                for _ in range(6):
                    yaw = math.atan2(tool[1], tool[0])
                    c, s = math.cos(yaw), math.sin(yaw)
                    ct, st = math.cos(theta), math.sin(theta)
                    rotation = np.array([[c*ct,-s,-c*st], [s*ct,c,-s*st], [st,0,ct]])
                    tool = xyz - rotation @ self.offset
                for solution in ik(tool, pitch, self.model.to_config()):
                    end = {**start, **solution["illustrative_joint_positions_not_for_execution"]}
                    try:
                        path_margin(start, end, self.model, top, self.up, limits, self.offset, clearance)
                    except ValueError:
                        continue
                    joints = ("3", "4", "5", "6")
                    length = max(abs(end[j]-start[j]) for j in joints)
                    count = max(1, math.ceil(length / profile["maximum_coarse_joint_delta"]))
                    self.motion_path = (self.config.get("motion_profile") if profile is profiles[0]
                                        else self.config["fallback_motion_profile"])
                    self.motion = profile
                    if self.version in ("3.1","3.2","3.3"):
                        self.report["planned_pitch_deg"]=float(pitch)
                        print("规划采用 XYZ(mm)、俯仰角(度)",np.round([*(xyz*10),pitch],2).tolist(),flush=True)
                    self.report["initial_raise"] = recovery
                    return [{j: round(start[j]+(end[j]-start[j])*i/count) for j in joints}
                            for i in range(1, count+1)]
        raise NoHoverPath("VLA 悬停目标在当前关节限位与净空下无可用路径")

    def descent_bias(self, joints):
        # Only use repeated downward drift within this grasp, never across runs.
        commands = self.report["commands"]
        if len(commands)<2 or commands[-1]["purpose"]!="near_correction":
            return {}
        if commands[-2]["purpose"] not in ("pre_approach","near_correction"):
            return {}
        checks = [c.get("readback_checks") for c in commands[-2:]]
        if not all(checks):
            return {}
        old, last = (items[-1] for items in checks)
        bias = {}
        for j, sign in (("4",-1),("5",1)):
            a,b = old["errors"][j]*sign,last["errors"][j]*sign
            if min(a,b)>0 and abs(joints[j]-last["positions"][j])<=1:
                bias[j]=sign*min(5,a,b)
        return bias

    def compensate32(self,state,delta,plan,height,minimum):
        """Correct repeatable J5 lag on decreasing targets. Check both possible responses."""
        commands=self.report["commands"]
        if not commands or commands[-1]["purpose"] not in ("pre_approach","near_correction"):
            return plan
        last=(commands[-1].get("readback_checks") or [None])[-1]
        j=state["joint_median"]
        if not last or abs(last["positions"]["5"]-j["5"])>1:
            return plan
        lag=last["errors"]["5"]
        if lag<2 or plan["targets"]["5"]>=j["5"]:
            return plan
        start,pitch=self.pose(j)
        # The approach has a different direction and load. Use a smaller correction there.
        cap=min(5,lag+2) if commands[-1]["purpose"]=="pre_approach" else min(8,lag)
        theta=plan["pitch_goal_deg"]
        for n in range(cap,0,-1):
            for angle in (theta,theta-1,theta-2,theta-3):
                if abs(angle-pitch)>6.01 or not pitch_in_profile(angle,self.motion,0):
                    continue
                try:
                    alt=plan_step(self.model,j,delta*plan["requested_step_scale"],angle,
                                  self.offset,self.limits(state),height,self.up,minimum,joint_bias={"5":n})
                except ValueError:
                    continue
                end,p=self.pose({**j,**alt["targets"]})
                expected,q=self.pose({**j,**alt["expected_joint_positions"]})
                if (alt["feedback_detectable"] and alt["expected_joint_positions"]["5"]<j["5"]
                        and pitch_in_profile(p,self.motion,0) and pitch_in_profile(q,self.motion,0)
                        and expected[2]<start[2] and expected[2]<end[2]<=start[2]+.35
                        and np.linalg.norm((end-expected)[:2])<=.3):
                    alt.update(requested_step_scale=plan["requested_step_scale"],
                               pitch_selection="j5_readback_reserve",uncompensated_targets=plan["targets"],
                               zero_bias_height_mm=float((end[2]-self.support)*10),
                               expected_height_mm=float((expected[2]-self.support)*10))
                    print(f"5号上步偏高 {lag} 格，本步补偿 {n} 格，预计高度 {alt['expected_height_mm']:.2f} mm，"
                          f"偏差消失时 {alt['zero_bias_height_mm']:.2f} mm",flush=True)
                    return alt
        return plan

    def near_motion(self, state, proposal, region):
        joints = state["joint_median"]
        point, _ = self.pose(joints)
        delta = vector(proposal["delta_mm"], 3) / 10
        horizontal = not self.raw and proposal["phase"] == "align_horizontally"
        if not self.raw:
            delta[2] = 0. if horizontal else float(np.clip(delta[2], -.5, .5))
            limit = self.motion["maximum_near_step_cm"]
            delta *= min(1., limit / max(np.linalg.norm(delta), 1e-9))
        height = point[2] - self.support
        minimum = self.motion["minimum_nominal_pad_height_cm"]
        if not self.raw:
            minimum = max(minimum, height-.05 if horizontal else region["tcp_height_range_cm"][0])
        requested = (np.asarray(point)+delta)*10
        detail = (f"当前距台面 {height*10:.2f} mm，请求高度 {requested[2]-10*self.support:.2f} mm，"
                  f"路径下限 {minimum*10:.2f} mm")
        label = "原始位移直用" if self.raw else "限幅后"
        print(f"VLA 建议 XYZ (mm)： {proposal['delta_mm']} ，{label} (mm)： {np.round(delta*10,2).tolist()}",
              file=sys.stderr,flush=True)
        try:
            plan = choose_step(self.model, joints, delta, self.offset, self.limits(state), height, self.up,
                               minimum, self.motion["preferred_nominal_pitch_deg"],
                               self.motion["nominal_pitch_range_deg"], horizontal_only=horizontal,
                               allow_step_scaling=not self.raw)
        except ValueError as exc:
            if height < minimum:
                raise ValueError(f"TCP 路径起点已低于下限，{detail}，本步未下发") from exc
            raise ValueError(f"近景规划失败，{detail}。{exc}") from exc
        if self.version in ("3.2","3.3") and delta[2]<0 and not self.report.get("bottle"):
            adjusted=self.compensate32(state,delta,plan,height,minimum)
            if adjusted is not plan:
                return adjusted
        check_z=delta[2]
        if self.version in ("3.2","3.3") and "original_delta_mm" in proposal:
            check_z=min(check_z,vector(proposal["original_delta_mm"],3)[2]/10)
        if (self.version in ("3.1","3.2","3.3") and delta[2]<0 and
                height+check_z <= region["tcp_height_target_cm"]):
            measured = self.descent_bias(joints)
            for cap in range(max(map(abs, measured.values()), default=0), 0, -1):
                bias = {j: max(-cap,min(cap,v)) for j,v in measured.items()}
                try:
                    corrected = plan_step(self.model,joints,delta*plan["requested_step_scale"],
                                          plan["pitch_goal_deg"],self.offset,self.limits(state),
                                          height,self.up,minimum,joint_bias=bias)
                except ValueError:
                    continue
                endpoint = {**joints,**corrected["targets"]}
                commanded, pitch = self.pose(endpoint)
                expected, _ = self.pose({**joints,**plan["targets"]})
                if (expected[2] < commanded[2] < point[2] and
                        corrected["expected_joint_positions"] == plan["targets"] and
                        np.linalg.norm((commanded-expected)[:2]) <= .45 and
                        pitch_in_profile(pitch,self.motion,0) and corrected["feedback_detectable"]):
                    corrected.update(requested_step_scale=plan["requested_step_scale"],
                                     pitch_selection=plan["pitch_selection"],
                                     uncompensated_targets=plan["targets"],
                                     zero_bias_height_mm=float((commanded[2]-self.support)*10))
                    print(f"保持 VLA 位移，修正连续舵机偏差 {bias}，偏差消失时预计距台面 "
                          f"{corrected['zero_bias_height_mm']:.2f} mm", flush=True)
                    return corrected
        return plan

    def register_board(self, frame, selection, target):
        import hashlib
        from register_current_scene import register

        self.report["stage"] = "register_board"
        self.save()
        profile = self.config.get("board_profile")
        image = Path(frame["image"])
        calibration = Path(self.config["calibration"])
        cal = json.loads(calibration.read_text(encoding="utf-8"))
        mount = next(c for c in cal["candidates"] if c["mount_hypothesis"] == "pitch_tool")
        camera = (robot_frame(frame["before"]["joint_median"], self.model, "pitch_tool")
                  @ np.asarray(mount["T_mount_camera_cm"]))
        box = {"xyxy": selection["box"], "class_id": target["class_id"],
               "confidence": selection["text_confidence"]}
        observation = {"type": "commissioning_box_observation", "image": str(image.resolve()),
                       "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                       "before": frame["before"], "after": frame["after"],
                       "jpeg_integrity": frame["integrity"], "ocr": {},
                       "calibration": str(calibration.resolve()), "arm_motion_commands_sent": False,
                       "detection": {"target": target, "selected": box, "boxes": [box],
                                     "status": "target_found", "source": "vla11"},
                       "geometry": {"T_base_camera_cm": camera.tolist()}}
        path = self.output.with_name(self.output.stem + "_first_frame.json")
        path.write_text(json.dumps(observation, ensure_ascii=False, indent=2), encoding="utf-8")
        registered = register(path, motion=self.motion, board_profile=Path(profile) if profile else None)
        scene = json.loads(registered.read_text(encoding="utf-8"))["scene_registration"]
        geometry = scene["nominal_scene_geometry"]
        self.box_top = vector(geometry["box_top_center_base_cm"], 3)
        self.up = -vector(geometry["support_down_normal_base"], 3)
        self.up /= np.linalg.norm(self.up)
        self.report.update(registered_scene=str(registered), board_pose_rmse_px=scene["board_pnp_rmse_px"])
        self.save()
        return registered

    def grasp_with_board(self, camera, registered):
        from guarded_visual_approach import main as correct
        from verify_same_box_grasp import main as verify

        self.report["stage"] = "near"
        self.save()
        frame, _ = self.observe(camera, "hover_observation")
        handoff = self.output.with_name(self.output.stem + "_hover.json")
        handoff.write_text(json.dumps({"source": str(registered), "hover_motion_completed": True,
                                       "captures": [frame]}, ensure_ascii=False, indent=2), encoding="utf-8")
        common = ["--port", camera.port, "--arm-url", self.arm_url, "--execute"]
        motion = ["--motion-profile", self.motion_path] if self.motion_path else []
        self.report["stage"] = "near"
        self.save()
        vla_mode = "--vla-raw" if self.raw else "--vla"
        approach = correct([*common, *motion, "--observation", str(registered),
                            "--hover-report", str(handoff), vla_mode], camera, vla_policy=self.worker)
        self.report.update(stage="verify", approach_report=str(approach))
        self.save()
        strength = ["--strength", str(self.config["strength"])] if "strength" in self.config else []
        options = {"vla_worker":self.worker} if self.version=="2.0" else {}
        result = verify([str(approach), *common, *strength], camera, **options)
        self.report.update(verification=str(result), **{
            key: value for key, value in json.loads(result.read_text(encoding="utf-8")).items()
            if key in ("grasp_confirmed", "grasp_quality_validated", "jaw_target")})
        if not self.report["grasp_confirmed"]:
            raise RuntimeError("标定板验收没有确认持物")
        self.report.update(status="held_verified", stage="complete")
        self.save()
        return self.report

    def run(self, camera):
        request = self.instruction
        exact_names = {key for key, name, *_ in MEDICINES if name in request}
        if self.version in ("3.0","3.1","3.2","3.3") and not exact_names:
            from vla_bottle30 import route_bottle,run_bottle
            if route_bottle(self):
                return run_bottle(self,camera)
        use_language = self.version == "1.16" or (self.version in V12_BOX_VERSIONS and not exact_names)
        if self.version == "1.15" or use_language:
            from vla_grounding_v115 import Grounding115
            grounding = Grounding115()
        else:
            grounding = Grounding()
        if use_language:
            self.report["stage"] = "language"
            result = self.worker.query("language", instruction=request)
            profile_id = result["profile_id"]
            self.report["language"] = result
            self.save()
            if profile_id is None:
                raise ValueError("语言模型无法确认目标药品，请补充药名")
            requested = medicine_by_id(profile_id)
            if exact_names and exact_names != {requested["id"]}:
                raise ValueError("语言模型的判断与指令中的完整药名不符")
            side = POSITION.search(request)
            request = "夹取" + (side.group() + "的" if side else "") + requested["name"]
        first, state = self.observe(camera, "identify")
        require_start_state(state["joint_median"], motion=self.motion)
        if self.version in ("2.4","2.41","3.0","3.1","3.2","3.3"):
            key=requested["id"] if use_language else next(iter(exact_names)) if len(exact_names)==1 else None
            if key in ("med_003","erythromycin","hydrocortisone_butyrate"):
                first,state=self.active_observation(camera,first,state,key)
                if first is None:return self.report
        proposals = self.worker.query("propose", image=first["image"])["boxes"]
        if self.version=="2.0":
            center=vector(self.worker.query("select",image=first["image"],instruction=self.instruction)["center"],2)
            self.report["expert_center_px"]=center.tolist()
            proposals=sorted(proposals,key=lambda p:np.linalg.norm(np.array(p["box"]).reshape(2,2).mean(0)-center))
        self.report["first_frame_proposals"] = proposals
        try:
            selection = grounding.select(first["image"], request, [item["box"] for item in proposals])
        except ValueError as exc:
            if (not self.boardless21 or (len(proposals)!=1 and not (self.version=="3.3" and len(proposals)==2)) or
                    not str(exc).startswith(("读到了目标文字","没有在照片中确认"))):
                raise
            selection = retry_label(grounding.engine, first["image"], request, proposals)
        selected_id = selection.get("profile_id")
        target = medicine_by_id(selected_id) if selected_id else supported_profile(selection, request)
        if target is None and self.version in V12_BOX_VERSIONS:
            target = v12_fragment_profile(selection, proposals, request)
            if target:
                selection["profile_evidence"] = "v12_box_and_unique_ocr_fragment"
        self.report.update(selection=selection, target=target)
        self.save()
        if use_language and (target is None or target["id"] != requested["id"]):
            raise ValueError("照片中没有确认语言模型判断的药品")
        if target is None:
            if exact_names:
                raise ValueError(f"已登记药品的首图核对未通过：盒面 OCR 读到「{selection['text']}」，无法确认所选框对应指令中的药品")
            self.report["status"] = "identified_without_grasp_profile"
            self.save()
            if self.preview:
                return self.report
            raise ValueError("已按文字定位药盒。该盒型尚缺已验证的抓取配置和动作权重")
        if self.boardless21:
            from vla_text_grounding import box_overlap
            matches = [p for p in proposals if p["profile_id"]==target["id"]
                       and box_overlap(p["box"],selection["box"])>.35]
            if len(matches)!=1:
                raise ValueError("药名文字与视觉模型没有指向同一个候选框")
            selection["box"]=matches[0]["box"]
            self.first_label=(first["image"],selection["box"])
        registered = self.register_board(first, selection, target) if self.use_board else None
        self.report["stage"] = "hover"
        self.save()
        xyz, pitch = self.pose(state["joint_median"])
        scene_inputs = {"top_mm": (self.box_top * 10).tolist(), "up": self.up.tolist()} if self.version in BOARD_VERSIONS else {}
        if self.version=="2.0":
            scene_inputs["instruction"]=self.instruction
        if self.version in ("3.1","3.2","3.3"):
            scene_inputs["instruction"]=self.instruction
        if self.visual_level:
            scene_inputs["measure_support"]=True
            self.report["support_reference_cm"]=self.reference_z
            self.save()
        elif self.boardless21:
            scene_inputs["level_mm"]=None if self.support is None else check_support(self.support)*10
            self.report["support_z_cm"]=self.support
            self.save()
        if self.version in ("1.4","2.0"):
            self.worker.near_context = scene_inputs.copy()
            if self.version=="2.0":
                self.worker.near_context["length_axis"]=json.loads(registered.read_text(encoding="utf-8"))["geometry"]["selected"]["length_axis_base"]
        try:
            reply = self.worker.query("hover", **first_values(first), **scene_inputs, box=selection["box"],
                                      target=target["id"], start=[*(xyz*10), pitch])
        except (ValueError,RuntimeError) as exc:
            if self.boardless21 and self.support is not None and "目标平面与相机视线不符" in str(exc):
                raise ValueError(f"{exc}。本轮 --vla-support-z-cm {self.support:+g}。"
                                 "请核对台面相对机械臂底座原点的 Z 坐标，低于原点时填负数，单位为厘米。") from exc
            raise
        if (self.version in ("3.2","3.3") and self.visual_level and self.reference_z is not None
                and "support_before_lookup_cm" not in self.report):
            level=float(reply["scene"]["top"][2])-10*target["dimensions_cm"][2]
            if 7.000000001<abs(level-10*self.reference_z)<=10 and 0<=reply["scene"]["cost"]<=1.5:
                self.report["height_retry"]=dict(image=first["image"],level_mm=level,scene=reply["scene"])
                print("测高接近边界，原位补拍一次，重新选框、核对药名和测高",flush=True)
                again,current=self.observe(camera,"height_retry")
                if max(abs(a-b) for a,b in zip(first["state"],again["state"]))>3:
                    raise ValueError("原位复测时关节位置改变")
                boxes=self.worker.query("propose",image=again["image"])["boxes"]
                chosen=grounding.select(again["image"],request,[b["box"] for b in boxes])
                same=[b for b in boxes if b["profile_id"]==target["id"]
                      and box_overlap(b["box"],selection["box"])>.75 and box_overlap(b["box"],chosen["box"])>.35]
                if len(same)!=1 or chosen.get("profile_id") not in (None,target["id"]):
                    raise ValueError("测高补拍未确认同一药盒")
                chosen["box"]=same[0]["box"]
                xyz,pitch=self.pose(current["joint_median"])
                reply=self.worker.query("hover",**first_values(again),**scene_inputs,box=chosen["box"],
                                        target=target["id"],start=[*(xyz*10),pitch])
                other=float(reply["scene"]["top"][2])-10*target["dimensions_cm"][2]
                self.report["height_retry"]["second_mm"]=other
                self.save()
                if abs(other-level)>3:
                    raise ValueError("两次原位测高相差超过 3 mm，无法确认台面")
                first,state,selection=again,current,chosen
                self.first_label=(first["image"],selection["box"])
                self.report.update(selection=selection,first_frame_proposals=boxes,stage="hover")
        goal = vector(reply["goal"], 4)
        if self.version in ("3.1","3.2","3.3"):
            self.report["action31"]=vector(reply["action31"],4).tolist()
            print(f"V{self.version} 模型悬停 XYZ(mm)、俯仰角(度)",goal.round(2).tolist(),flush=True)
        if self.boardless21:
            self.scene=reply["scene"]
            self.report["boardless_scene"]=self.scene
            self.box_top=vector(self.scene["top"],3)/10
            inferred=self.box_top[2]-target["dimensions_cm"][2]
            self.save()
            if not self.visual_level and not 0 <= self.scene["cost"] <= 1.5:
                raise ValueError("无板首图盒边不可靠")
            if self.visual_level:
                self.accept_height(first,state,float(inferred))
            elif self.support is None:
                if not self.preview:raise ValueError("实机需要实测支撑高度")
                self.support=inferred
                self.report["estimated_support_only"]=True
            elif abs(inferred-self.support)>.7:
                raise ValueError(f"推算台面 {inferred*10:.1f} mm 与输入 {self.support*10:.1f} mm 相差超过 7 mm")
            if not self.visual_level:
                self.box_top[2]=max(self.box_top[2],self.support+target["dimensions_cm"][2])
        if self.version=="2.0":
            self.report["expert_hover_shadow_mm"]=reply["expert_xyz_mm"]
        self.report["hover_xyz_mm_pitch_deg"] = goal.tolist()
        if "uncorrected_goal" in reply:
            self.report["uncorrected_hover_xyz_mm_pitch_deg"] = reply["uncorrected_goal"]
        waypoints = []
        smooth = 0
        if self.use_board or self.support is not None:
            from approach_grasp_candidate import execution_waypoints
            if not self.use_board:
                self.support = check_support(self.support)
                self.report["support_z_cm"] = self.support
            planned = self.hover_paths(goal, state, target)
            single = self.config.get("single_segment_pregrasp", True)
            waypoints = execution_waypoints(planned, single)
            smooth = 3000 if single else 0
            self.report.update(hover_waypoints=waypoints, original_segment_count=len(planned),
                               single_segment_pregrasp=single, smooth_duration_ms=smooth)
        if self.preview:
            self.report["status"] = "hover_preview" if "hover_waypoints" in self.report else "proposal_preview"
            self.save()
            return self.report
        self.save()
        if smooth and waypoints and not state["status"]["data"].get("capabilities", {}).get("host_smooth_move_supported"):
            raise RuntimeError("机械臂服务未声明支持平滑移动，无法执行单段预接近")
        recovery = self.report.get("initial_raise")
        if recovery is not None:
            self.report["stage"] = "initial_raise"
            self.save()
            state = self.move(recovery["targets"], state, "initial_raise")
        self.report["stage"] = "hover"
        self.save()
        top = self.box_top if self.box_top is not None else np.array([0., 0., self.support + target["dimensions_cm"][2]])
        for waypoint in waypoints:
            from approach_grasp_candidate import path_margin
            joints = state["joint_median"]
            path_margin(joints, {**joints, **waypoint}, self.model,
                        top, self.up,
                        self.limits(state), self.offset, self.motion["pregrasp_min_top_clearance_cm"])
            state = self.move(waypoint, state, "pre_approach", smooth_duration_ms=smooth)
        if self.version in ("3.1","3.2","3.3"):
            self.log_hover_readback(state)
        if self.use_board:
            return self.grasp_with_board(camera, registered)
        return self.grasp(camera, grounding, target)

    def grasp(self, camera, grounding, target):
        from grasp_medicine import motion_for_box
        region = motion_for_box(self.motion, {"geometry": {"assumed_box_dimensions_cm":
                                                            target["dimensions_cm"]}})["grasp_region"]
        near_frames=[]
        index = 0
        retaken = False
        while index <= self.motion["maximum_near_corrections"]:
            frame, state = self.observe(camera, "near")
            self.print_visual_step(frame,index,region)
            if self.version in ("2.4","2.41","3.0","3.1") and hasattr(self,"first_label"):
                from vla_label21 import label_match
                frame["print_match"]=label_match(*self.first_label,frame["image"],check_print=True)
                near_frames.append(frame)
            self.save()
            extra={"scene":self.scene} if self.boardless21 else {}
            if self.version in ("2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"):
                extra=dict(instruction=self.instruction,height_mm=frame["tcp_estimate"]["height_mm"],
                           target_height_mm=10*region["tcp_height_target_cm"])
            elif self.version=="2.2":
                extra={"instruction":self.instruction}
            elif self.version=="2.1-direct":
                extra={"instruction":self.instruction,"raw":self.raw}
                if not self.raw:
                    extra["scene"]=self.scene
            proposal = self.worker.query("near", **first_values(frame), target=target["id"], index=index,**extra)
            frame["proposal"] = proposal
            if self.version in ("2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"):
                print(f"V{self.version} 闭爪检查得分 {proposal['close_score']:.3f}，动作 {proposal['phase']}",
                      file=sys.stderr,flush=True)
            self.save()
            direct=self.version=="2.1-direct" and proposal.get("candidate")=="smolvla_direct21"
            if self.version in ("2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"):
                direct=proposal.get("candidate")==("smolvla_direct23" if self.version in ("2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3") else "smolvla_direct22")
            if (self.version in ("2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3") or (self.raw and self.version=="2.1-direct")) and not direct:
                raise ValueError("服务没有返回直接预测结果，请核对服务版本")
            if self.boardless21 and not direct:
                along,across,z=vector(proposal["remaining_local_mm"],3)
                fallback=self.version=="2.1-direct" and proposal.get("candidate")=="vision_without_edges21"
                if not fallback and not 0 <= proposal["edge_cost"] <= 1.5:
                    raise ValueError("无板近图未能可靠找到盒边")
                if proposal["phase"] in ("descend_small_step","ready_for_closure_check"):
                    if abs(along)>14 or abs(across)>4:
                        raise ValueError("无板近图仍有横向偏差，暂停下降或闭爪")
                if proposal["phase"]=="descend_small_step":
                    dz=vector(proposal["delta_mm"],3)[2]
                    if z>=-2.5 or dz>=0:raise ValueError("下降建议与剩余高度不符")
                    proposal=dict(proposal,delta_mm=[0.,0.,max(dz,-5.,z*.5)])
                if proposal["phase"]=="ready_for_closure_check" and not -2.5<=z<=7:
                    raise ValueError("无板估计未进入闭爪高度")
            if proposal["phase"] == "ready_for_closure_check":
                print("VLA 建议进入闭爪检查",file=sys.stderr,flush=True)
                point, pitch = self.pose(state["joint_median"])
                lo, hi = region["tcp_height_range_cm"]
                if not lo <= point[2]-self.support <= hi or not pitch_in_profile(pitch, self.motion):
                    raise ValueError("VLA 建议闭爪时的回读姿态超出接触区间")
                if self.version in ("3.2","3.3"):
                    frame["closure_basis"]=dict(policy="vla_and_pose",height_mm=float((point[2]-self.support)*10),
                                                pitch_deg=float(pitch))
                    self.save()
                    print("VLA 建议闭爪，高度和俯仰角通过，沿用首图选药结果",flush=True)
                    return self.lift(camera, target, frame, state)
                # Earlier versions recheck the package at the closing pose.
                if self.boardless21:
                    from vla_label21 import label_match, consistent
                    use_print=self.version in ("2.3","2.31","2.4","2.41","3.0","3.1")
                    selected=(frame["print_match"] if "print_match" in frame else
                              label_match(*self.first_label,frame["image"],check_print=use_print))
                    frame["closure_evidence"]=selected
                    self.save()
                    if not consistent(selected,allow_print=use_print):
                        from vla_label21 import tracked_center, print_supported
                        if not print_supported(selected,allow_print=use_print):
                            raise ValueError(f"闭爪前包装匹配证据不足，匹配结果 {selected}")
                        edges=tracked_center(near_frames) if self.version in ("2.4","2.41","3.0","3.1") else None
                        if not edges and self.version=="3.1":
                            from vla_label21 import visible_sides31
                            edges=visible_sides31(near_frames)
                        offset=selected["center"][0]-320
                        if not edges:
                            raise ValueError(f"首图投影中心偏移 {offset:+.1f} px，超过 ±35 px，近图未能独立确认居中")
                        frame["closure_near_edges"]=edges
                        print(f"最近两帧包装匹配，首图投影偏移 {offset:+.1f} px，近图盒边中心 {edges[-1]['center']:.1f} px，允许闭爪",flush=True)
                else:
                    selected = grounding.select(frame["image"], "夹取" + target["name"])
                    cx = (selected["box"][0] + selected["box"][2])/2
                    if abs(cx - 320) > 35:
                        raise ValueError("闭爪前目标投影偏离夹爪中轴")
                frame["closure_evidence"] = selected
                self.save()
                return self.lift(camera, target, frame, state)
            if self.version in ("3.1","3.2","3.3") and proposal["phase"]=="observation_unreliable" and not retaken:
                retaken=True
                frame["stationary_retake"]=True
                print("VLA 判断近图不可靠，原地补拍一次，未下发动作",flush=True)
                continue
            if proposal["phase"] not in ("align_horizontally", "descend_small_step"):
                raise ValueError(f"近图模型请求暂停，判断为 {proposal['phase']}，已纠偏 {index} 次")
            if index == self.motion["maximum_near_corrections"]:
                raise ValueError(f"已用完 {index} 次近景纠偏，VLA 仍未建议闭爪")
            plan = self.near_motion(state, proposal, region)
            frame["motion_preview"] = plan
            self.save()
            after=self.move(plan["targets"], state, "near_correction")
            if self.version in ("3.2","3.3"):
                change=(self.pose(after["joint_median"])[0]-self.pose(state["joint_median"])[0])*10
                plan["readback_delta_mm"]=change.tolist()
                print("回读推算 XYZ 位移(mm)",change.round(2).tolist(),flush=True)
                self.save()
            index += 1

    def lift_delta(self, baseline, target):
        delta = vector(self.worker.query("lift", **first_values(baseline), target=target["id"])["delta_mm"], 3) / 10
        if not 1.3 <= delta[2] <= 2.7 or np.linalg.norm(delta[:2]) > .45:
            raise ValueError("VLA 试提建议超出已验证的试提范围")
        return delta

    def lift(self, camera, target, baseline, state):
        self.report["stage"] = "close"
        self.save()
        require_start_state(state["joint_median"], motion=self.motion)
        goal = self.config.get("strength", target["close_target"])
        lo, hi = self.limits(state)[1]
        if not lo <= goal <= hi:
            raise ValueError("闭爪目标超出夹爪舵机限位")
        self.report["jaw_target"] = goal
        if self.version not in ("2.4","2.41","3.0","3.1","3.2","3.3"):
            joints = state["joint_median"]
            point, pitch = self.pose(joints)
            delta = self.lift_delta(baseline, target)
            args = (self.model, joints, delta, pitch, self.offset, self.limits(state),
                    point[2]-self.support, self.up, self.motion["minimum_nominal_pad_height_cm"])
            self.report["preclosure_lift_preview"] = plan_step(*args)
        else:
            self.report["preclosure_lift_preview_skipped"]=True
        self.save()
        state = self.move({"1": goal}, state, "close", tolerance=40)
        band = loaded_jaw_band(goal)
        samples = [next(v["position"] for v in sample["data"]["joint_positions"] if v["id"] == 1)
                   for sample in state["pose_samples"]]
        self.report["jaw_samples"] = samples
        self.save()
        if not stable_loaded(samples, band):
            raise ValueError(f"闭爪读数 {samples} 没有通过稳定持物范围 {band}")
        self.report["stage"] = "lift"
        if self.version in ("2.4","2.41","3.0","3.1","3.2","3.3"):
            self.report.update(closure_confirmed=True, trial_lift_completed=False,
                               travel_allowed=False, grasp_confirmed=False, grasp_quality_validated=False)
            self.save()
            print(f"已闭爪，目标 {goal}，回读 {samples}，开始试提",flush=True)
            delta = self.lift_delta(baseline, target)
        joints = state["joint_median"]
        point, pitch = self.pose(joints)
        limits = self.limits(state)
        height = point[2]-self.support
        minimum = self.motion["minimum_nominal_pad_height_cm"]
        try:
            plan = plan_step(self.model, joints, delta, pitch, self.offset, limits, height, self.up, minimum)
        except ValueError:
            if self.version not in ("2.4","2.41","3.0","3.1","3.2","3.3") or not self.motion.get("adaptive_pitch_search"):
                raise
            plan = choose_step(self.model, joints, delta, self.offset, limits, height, self.up, minimum,
                               preferred_pitch=pitch, pitch_range=self.motion["nominal_pitch_range_deg"],
                               allow_step_scaling=False)
        self.report["lift_plan"] = plan
        self.save()
        self.move(plan["targets"], state, "lift")
        if self.version in ("2.4","2.41","3.0","3.1","3.2","3.3"):
            self.report.update(status="vla24_lifted", trial_lift_completed=True)
            self.save()
            print("试提动作完成，跳过持物验收",flush=True)
            return self.report
        after, lifted = self.observe(camera, "verify")
        time.sleep(3)
        held = self.read()
        verification = self.worker.query("verify", **first_values(after), target=target["id"],
                                         previous=baseline["image"], previous_state=baseline["state"])
        self.report["verification"] = verification
        self.report["stable_hold_feedback"] = stable_hold_feedback(lifted, held, band)
        self.save()
        self.report["closure_confirmed"] = True
        self.report["trial_lift_completed"] = True
        if not verification["confirmed"] or not self.report["stable_hold_feedback"]:
            if self.boardless21:
                self.report.update(travel_allowed=False,hold_outcome="uncertain")
                self.save()
                raise ValueError("已完成试提，持物证据不足，保持现场，禁止返程")
            raise ValueError("试提后未得到模型与舵机读数共同确认的持物证据")
        # The verifier was trained on a small holdout. Report its evidence
        # separately for commissioning and leave travel authorization to the supervisor.
        self.report.update(status="vla21_held_candidate" if self.boardless21 else "vla11_held_candidate",
                           model_hold_confirmed=True, travel_allowed=False)
        self.save()
        return self.report


def first_values(frame):
    return {key: frame[key] for key in ("image", "state")}


def run_pipeline(config, output, instruction, *, preview):
    from grasp_controller import resolve_port
    trial = Trial(config, output, instruction, preview=preview)
    trial.save()
    try:
        trial.worker.start()
        with VisionTaskSession(resolve_port(config["camera_port"]), "vla11",
                               images=ROOT/"vision_grasp_images"/datetime.now().strftime("%Y%m%d"),
                               baudrate=config["camera_baudrate"], boot_wait=config.get("camera_boot_wait", 5),
                               runner=SimpleNamespace(target={"id": "vla11", "name": instruction})) as camera:
            return trial.run(camera)
    except Exception as error:
        trial.report.update(status="failed", error=str(error))
        trial.save()
        raise RuntimeError(f"VLA {trial.version} {trial.report.get('stage', 'startup')} 阶段停止：{error}。记录 {output}") from error
    finally:
        trial.worker.close()
