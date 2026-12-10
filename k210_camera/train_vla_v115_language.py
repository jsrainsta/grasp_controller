"""Fit the V1.15 medicine-name classifier from generated spelling variations."""
from collections import Counter
import json
from pathlib import Path

from grasp_medicine import MEDICINES

# Common homophones for the current catalog. The matcher also uses literal fragments.
SOUNDS = str.maketrans({"西": "昔", "希": "昔", "络": "洛",
                        "维": "韦", "伟": "韦", "尾": "韦", "煤": "霉"})
ENDINGS = ("软膏", "乳膏", "药膏", "药盒")


def features(text):
    return set(text) | {text[i:i+2] for i in range(len(text)-1)}


def samples(name):
    stem = name[:-2]
    yield name
    yield stem
    for i in range(1, len(stem)):
        yield stem[:i] + name[-2:]
        yield stem[:i] + stem[i+1:] + name[-2:]
    for i in range(1, len(stem)):
        yield stem[:i] + stem[-1:] + name[-2:]


def train(output):
    data = {}
    for key, name, _, _ in MEDICINES:
        examples = set(samples(name))
        counts = Counter(feature for phrase in examples for feature in features(phrase))
        data[key] = {"samples": len(examples), "features": dict(sorted(counts.items()))}
    output.write_text(json.dumps({"version": "1.15", "classes": data}, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")


if __name__ == "__main__":
    train(Path(__file__).with_name("vla_v115_language_model.json"))
