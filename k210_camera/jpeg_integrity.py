"""Check decoder diagnostics without redirecting another thread's stderr."""
import atexit
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Lock, Thread


_decoder = None
_decoder_lock = Lock()


class _Decoder:
    def __init__(self):
        self.diagnostics = TemporaryFile(buffering=0)
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.diagnostics,
                text=True, encoding="utf-8")
        except BaseException:
            self.diagnostics.close()
            raise
        self.replies = Queue()
        Thread(target=self._read_replies, name="jpeg-decoder-replies", daemon=True).start()

    def _read_replies(self):
        try:
            for line in self.process.stdout:
                self.replies.put(line)
        finally:
            self.replies.put(None)

    def decode(self, path):
        self.process.stdin.write(json.dumps(str(path)) + "\n")
        self.process.stdin.flush()
        try:
            line = self.replies.get(timeout=10)
        except Empty as error:
            raise TimeoutError("JPEG 解码超过 10 秒") from error
        # The child is idle between requests. Read only the stderr from this
        # request, including native libjpeg output.
        self.diagnostics.seek(0)
        diagnostic = self.diagnostics.read().decode("utf-8", errors="replace").strip()
        self.diagnostics.seek(0)
        self.diagnostics.truncate()
        if line is None:
            returncode = self.process.poll() or 1
            return None, diagnostic or "JPEG 解码进程未返回结果", returncode
        return json.loads(line), diagnostic, 0

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
        self.diagnostics.close()


def _close_decoder():
    global _decoder
    if _decoder is not None:
        _decoder.close()
        _decoder = None


atexit.register(_close_decoder)


def check_jpeg(path):
    global _decoder
    path=Path(path).resolve()
    raw=path.read_bytes()
    if len(raw)>30*1024*1024 or not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):
        return {"valid":False,"reason":"invalid_jpeg_markers_or_size"}
    with _decoder_lock:
        try:
            if _decoder is None:
                _decoder = _Decoder()
            shape, diagnostic, returncode = _decoder.decode(path)
        except (OSError, ValueError) as error:
            _close_decoder()
            return {"valid":False,"reason":"decoder_probe_failed","diagnostic":str(error)}
        if returncode or _decoder.process.poll() is not None:
            _close_decoder()
    if returncode or diagnostic:
        return {"valid":False,"reason":"decoder_reported_error_or_warning",
                "diagnostic":diagnostic,"returncode":returncode}
    if shape!=[480,640,3]:
        return {"valid":False,"reason":"unexpected_decoded_shape","shape":shape}
    return {"valid":True,"reason":"decoded_without_reported_warning","shape":shape}


def _serve():
    import cv2
    import numpy as np

    for line in sys.stdin:
        path = json.loads(line)
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        print(json.dumps(None if image is None else list(image.shape)), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _serve()
