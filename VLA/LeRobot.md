# 取药小车 LeRobot 数据交接

这批样本用于微调 SmolVLA，任务是预接近后让张开的夹爪对准阿昔洛韦乳膏盒。训练标签是夹爪末端的三轴计划位移。首版使用 K210 单路近图和对应的六路舵机回读。

## 已生成的数据

输出在 `VLA/runs/lerobot_acyclovir_v1`，约 4.46 MB。使用 LeRobot v3 的 Parquet 和元数据布局。K210 原始 JPG 直接嵌入 Parquet，无需另外复制图像或者生成视频。

| 文件夹 | 示范轮数 | 步数 | 用途 |
| --- | ---: | ---: | --- |
| `train` | 29 | 85 | 首次微调 |
| `test` | 2 | 5 | 12 月 4 日整轮留出，单独回放 |

两份目录各自是独立数据集。内部的 `meta/info.json` 使用 LeRobot 默认的本地 `train` 索引名；实际用途以上表目录为准。训练入口只传外层 `train` 目录。输入来源仍可在 `data/steps.jsonl` 查到。红霉素和丁酸氢化可的松记录仍保存在原清单，首版只训练阿昔洛韦乳膏。

## 一行样本里有什么

| 字段 | 具体含义 |
| --- | --- |
| `observation.images.k210` | 动作前的 K210 RGB 近图，640×480 |
| `observation.state` | 同一时刻 ID 1 至 6 的舵机回读，单位为原始舵机单位 |
| `action` | 规划的夹爪末端 `[dx, dy, dz]`，以机械臂基座为参考，单位厘米 |
| `task_index` | 对应任务表里的英文指令 |

每个数据集的 `provenance.jsonl` 留有来源轮次、真实时间、动作后图片索引、视觉估算实动和闭爪及试提证据。实动估算与计划值都保留，模型学习的是计划值。闭爪稳定但试提未通过的记录可用于纠偏示范，持物与质量标志仍按原日志记录。

LeRobot 索引使用 `fps=1` 形成等间隔逻辑帧。K210 原始采图间隔由日志记录，线上按“新照片进来，预测一步”使用。当前数据没有末帧后续动作，因此没有补造零位移、闭爪或试提标签。

## 在本机重新生成

在项目根目录运行。已测试使用现有的 Anaconda 基础 Python，依赖 NumPy、Pandas、PyArrow 和 Pillow。

```powershell
python -X utf8 .\VLA\export_demos.py
D:\anaconda3\python.exe -X utf8 .\VLA\export_lerobot.py --output .\VLA\runs\lerobot_acyclovir_v2
```

已用 PyArrow 重新读取两份数据，逐条核对原始 JPEG 字节、六轴回读、三轴位移、任务索引、轮次边界以及训练与测试的照片隔离。共有 90 行通过。固定猜训练各轴位移中位数，在 5 步测试集上与原规划平均相差 3.32 mm。这是微调模型应对照的基线，衡量的是与现有规划的一致性。

## 接到百舸训练时怎么用

1. 把 `lerobot_acyclovir_v1/train` 作为训练数据根目录。先让所选环境的官方 `LeRobotDataset` 打开它并读取首末帧，确认能识别一张图、六维状态和三维动作。这个检查可以只用 CPU。百舸教程的 Lance 流程是其数据管理方案。这里交付的是本地 LeRobot v3 Parquet，使用 Lance 流程前需要导入或转换。
2. 从 `lerobot/smolvla_base` 开始微调时，按实际数据配置一项视觉输入 `observation.images.k210`、六维状态和三维动作。官方基础模型的配置列了三路相机和六维动作，需要在训练入口按上表适配。动作标尺使用本数据集统计。由于样本按纠偏动作采集，首版设置单步动作窗口 `chunk_size=1` 和 `n_action_steps=1`。
3. 先跑一个短训，确认损失为有限值且能保存、重新加载权重和处理器。然后用外层 `test` 离线回放，检查每轴位移误差，以及接近台面时是否预测了过大的下沉。5 步可检查流程。实机结论需要更多独立摆位和多轮对照。
4. 训练通过后再部署接口。输入为 K210 当前图、同一时刻的六路回读和任务，返回基座坐标下的 XYZ 厘米位移。现有主控负责逆解、限位、净空和动作回读。

本机已完成文件转换与逐行回读。官方 LeRobot 包目前未安装，本轮未运行官方加载器、GPU 训练或百舸部署。 [LeRobot v3 结构](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) · [SmolVLA 官方训练说明](https://huggingface.co/docs/lerobot/v0.4.4/smolvla) · [百舸 LeRobot 训练教程](https://cloud.baidu.com/doc/AIHC/s/jmwx5s5if)
