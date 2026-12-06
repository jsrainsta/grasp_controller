"""Send one saved image to the official OpenVLA API and print its action."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.error import URLError
from urllib.request import Request, urlopen

from PIL import Image
import json_numpy
import numpy as np


def predict(url, path, instruction, unnorm_key, timeout):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    payload = json_numpy.dumps({
        "image": pixels, "instruction": instruction, "unnorm_key": unnorm_key,
    })
    request = Request(url, data=payload.encode("utf-8"), headers={"Content-Type": "application/json"})
    started = perf_counter()
    with urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    result = json_numpy.loads(body)
    if isinstance(result, str):
        raise ValueError(f"OpenVLA returned {result!r}; check the server log and dataset key")
    if isinstance(result, dict):
        result = result.get("action")
    if isinstance(result, np.ndarray):
        result = result.tolist()
    if not isinstance(result, list) or len(result) != 7 or any(
        not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
        for value in result
    ):
        raise ValueError("expected seven finite action numbers")
    return {"action": result, "request_seconds": round(perf_counter() - started, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--unnorm-key", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18100/act")
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    try:
        print(json.dumps(predict(args.url, args.image, args.instruction, args.unnorm_key, args.timeout)))
    except (OSError, URLError, ValueError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")


if __name__ == "__main__":
    main()
