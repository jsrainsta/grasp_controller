"""Supported opt-in VLA versions and their local checkpoints."""

VERSIONS = {
    "1.1": "V1.1 首图和动作流程",
    "1.15": "支持药名片段、近音、颜色和左右位置",
    "1.16": "使用训练后的 SmolVLA 语言权重理解药名",
    "1.2": "使用新训练的首图框选权重",
    "1.3": "沿用 V1.2 首图，使用带板悬停校正",
    "1.4": "沿用 V1.3 预接近，近图预测剩余距离并分步纠偏",
    "2.0": "SmolVLA 多阶段动作专家，保留现场标定及闭爪验收",
    "2.1-direct": "V2.1 近图实验，弱边缘转动作专家，--raw 全程直接预测近图动作",
    "3.3": "多药盒首图定位与双盒联合测高",
    "3.2": "药瓶偏位定位与近景下降修正",
    "3.1": "SmolVLA 图文与坐标联合预测盒瓶悬停位置和俯仰角",
    "3.0": "V2.41 药盒与直立奥美拉唑药瓶",
    "2.41": "继续训练低头判断，保留 V2.4 动作",
    "2.4": "按指定药盒判断是否需要抬头或后撤补拍",
    "2.31": "加强边缘、多盒和补拍首图定位，沿用 V2.3 动作",
    "2.3": "无板首图定位与结合夹爪高度的闭爪判断",
    "2.2": "近图直接使用 SmolVLA 图像、指令和回读预测动作",
    "2.1": "免现场标定板，按已知盒型定位并学习近图动作",
}

# V1.15 resolves language on the controller and uses the V1.1 inference worker.
WORKER_VERSIONS = {version: "1.1" if version == "1.15" else version for version in VERSIONS}
BOARD_VERSIONS = frozenset(("1.3", "1.4", "2.0"))
V12_BOX_VERSIONS = BOARD_VERSIONS | {"1.2","2.1","2.1-direct","2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"}
NEAR_DIR = "V1.4_near_20261212"
LANGUAGE_VERSIONS = V12_BOX_VERSIONS | {"1.16"}
LANGUAGE_DIR = "V1.16_language_20261211_run2"
BOX_DIR = "V1.2_first_frame_20261211_relative"
HOVER_DIR = "V1.3_hover_20261211"
