"""Measure repeated transfers of one frozen JPEG from the K210 trial firmware."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from jpeg_integrity import check_jpeg
from vision_task import VisionTaskSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--baudrate", type=int, choices=(230400, 460800, 921600), required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--boot-wait", type=float, default=15)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-sha256", help="使用另一档测试报告中的 sha256 核对同一张原图")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count 必须至少为 1")

    runner = SimpleNamespace(target={"id": "transfer_benchmark", "name": "传图测速"})
    expected = args.expected_sha256
    durations = []
    # Permit a fresh firmware run to create its frozen image without timing that shot.
    with VisionTaskSession(args.port, runner.target["id"], images=args.output,
                           baudrate=args.baudrate, boot_wait=args.boot_wait, runner=runner) as camera:
        for index in range(args.count + 1):
            print("预热取图" if index == 0 else f"传图 {index}/{args.count}", flush=True)
            result = camera.capture(f"transfer-{index}")
            if result["status"] != "captured":
                raise SystemExit(f"第 {index} 轮传图失败：{result['error']}")
            photo = Path(result["image_path"])
            integrity = check_jpeg(photo)
            if not integrity["valid"]:
                raise SystemExit(f"第 {index} 轮 JPEG 解码失败：{integrity}")
            digest = hashlib.sha256(photo.read_bytes()).hexdigest()
            if expected is None:
                expected = digest
            if digest != expected:
                raise SystemExit(f"第 {index} 轮照片的 SHA-256 不一致：{digest}")
            if index:
                durations.append(result["elapsed_s"])

    report = {"baudrate": args.baudrate, "verified_transfers": len(durations), "sha256": expected,
              "median_request_seconds": round(median(durations), 3),
              "request_seconds": [round(value, 3) for value in durations]}
    path = args.output / "benchmark.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"测速报告：{path.resolve()}")


if __name__ == "__main__":
    main()
