"""Supported opt-in VLA versions and their local checkpoints."""

VERSIONS = {
    "1.1": "V1.1 首图和动作流程",
    "1.15": "支持药名片段、近音、颜色和左右位置",
    "1.16": "使用训练后的 SmolVLA 语言权重理解药名",
    "1.2": "使用新训练的首图框选权重",
}

# V1.15 resolves language on the controller and uses the V1.1 inference worker.
WORKER_VERSIONS = {"1.1": "1.1", "1.15": "1.1", "1.16": "1.16", "1.2": "1.2"}
LANGUAGE_DIR = "V1.16_language_20261211_run2"
BOX_DIR = "V1.2_first_frame_20261211_relative"
