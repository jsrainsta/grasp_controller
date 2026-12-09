"""Local SmolVLA worker for opt-in box correction."""
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread


class NearPolicy:
    def __init__(self):
        root = Path(os.getenv("GRASP_VLA_ROOT", r"E:\medicine_vla"))
        model = root / "models/latest/smolvla-medarm"
        backbone = root / "models/smolvlm2-4cde9d2"
        python = root / ".venv/Scripts/python.exe"
        script = Path(__file__).resolve().parent.parent / "VLA/replay_smolvla_local.py"
        required = [python, script]
        required.extend(model / name for name in ("config.json", "model.safetensors",
            "selected.json", "policy_preprocessor.json", "policy_postprocessor.json"))
        required.extend(backbone / name for name in ("config.json", "tokenizer.json", "preprocessor_config.json"))
        for path in required:
            if not path.is_file():
                raise ValueError(f"缺少本地 VLA 文件：{path}")
        self.args = [str(python), "-B", "-X", "utf8", str(script), str(model),
                     "--backbone", str(backbone), "--worker"]
        self.env = {**os.environ, "HF_HOME": str(root / "hf-cache"), "HF_HUB_OFFLINE": "1",
                    "TEMP": str(root / "tmp"), "TMP": str(root / "tmp")}
        self.process = None
        self.lines = Queue()

    def _response(self, timeout):
        try:
            response = self.lines.get(timeout=timeout)
        except Empty as error:
            raise RuntimeError("本地 VLA 响应超时") from error
        if response is None:
            raise RuntimeError("本地 VLA 进程已退出，请查看前面的加载日志")
        if "error" in response:
            raise RuntimeError(f"本地 VLA 推理失败：{response['error']}")
        return response

    def _read(self):
        for line in self.process.stdout:
            try:
                value = json.loads(line)
            except ValueError:
                print(line.rstrip(), flush=True)
                continue
            if isinstance(value, dict):
                self.lines.put(value)
        self.lines.put(None)

    def start(self):
        self.process = subprocess.Popen(
            self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", env=self.env,
        )
        Thread(target=self._read, daemon=True).start()

    def predict(self, image, joints, target):
        if self.process is None:
            self.start()
        if not hasattr(self, "candidate"):
            self.candidate = self._response(120)["ready"]
        state = [joints[str(i)] for i in range(1, 7)]
        request = {"image": str(Path(image).resolve()), "state": state, "target": target}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        delta = self._response(20).get("delta_mm")
        if not isinstance(delta, list) or len(delta) != 3 or not all(
                isinstance(x, (int, float)) and math.isfinite(x) for x in delta):
            raise ValueError("VLA 没有返回有效的三轴位移")
        return delta

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
