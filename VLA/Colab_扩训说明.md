# SmolVLA 第 2 轮扩训

本轮仍然学习阿昔洛韦乳膏盒的近景纠偏。训练样本从 85 步扩到 119 步。新增 34 步来自 13 轮旧近景记录。其中 5 步所在轮次完成了近景接近，另 29 步所在轮次后来中止。每一步都要求动作到位后有可配对的下一张图，视觉估算的末端运动与计划同向，两个三维位移相差不超过 7.5 mm。估算仍依赖现有视觉几何。这些步骤可以用于模仿纠偏，闭爪和试提的验收标签没有随之改变。

训练从官方基础权重开始，沿用上一轮的归一化统计、批大小 1 和学习率。默认训练 500 次参数更新，相当于约 4.2 遍数据。程序会循环打乱样本，在第 0、100、300 和 500 步对同一批 5 条旧测试数据回放，保留逐步预测和汇总。沿用旧测试集便于比较 10 步版。此前已经看过这 5 条的结果，本轮把它们用于看训练走势，最终实机效果需另留新摆位评估。

## 在已有 Colab 会话运行

保持当前免费 T4 会话，沿用已经安装的环境、官方数据和基础权重。在现有 Notebook 底部新增一格，复制如下代码。上传窗口打开后，同时选择这两个小文件：

- [训练脚本](C:/Users/10766/Desktop/grasp_controller_handoff_20261109/VLA/train_smolvla_extended.py)
- [新增样本包](C:/Users/10766/Desktop/grasp_controller_handoff_20261109/VLA/runs/acyclovir_extra_corrections.zip)

```python
from google.colab import files

STEPS = 500
with stage("短训练", "模型下载"):
    uploaded = files.upload()
    required = {"train_smolvla_extended.py", "acyclovir_extra_corrections.zip"}
    if set(uploaded) != required:
        raise ValueError("请同时选择训练脚本和新增样本 ZIP。")
    for name in required:
        (WORK / name).write_bytes(uploaded.pop(name))
    RUN_ID = "run_extended_" + uuid.uuid4().hex[:8]
    log = WORK / f"{RUN_ID}.log"
    try:
        with log.open("w", encoding="utf-8") as output:
            result = subprocess.run(
                [str(PY), "-u", str(WORK / "train_smolvla_extended.py"), str(STEPS), RUN_ID],
                cwd=WORK, env={**ENV, "HF_HUB_OFFLINE": "1"},
                stdout=output, stderr=subprocess.STDOUT, timeout=2100,
            )
    finally:
        print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]))
        print("完整训练日志", log)
    if result.returncode:
        raise RuntimeError("扩训失败，具体原因见上方日志。")
    print("扩训完成", RUN_ID)
```

如果旧 Colab 会话已经断开，先用项目里的 [Colab Notebook](C:/Users/10766/Desktop/grasp_controller_handoff_20261109/VLA/SmolVLA_Colab_Free.ipynb) 在新免费 T4 会话跑第 1 至 5 格，再加上面这一格。

扩训程序会把最终权重、处理器和评估结果保存在新的 `RUN_ID` 目录。训练期间可以从该目录查看 `progress_evaluations.json`。训练正常结束后，可以继续用上一轮已修好的「第 7 格重试」重新加载最终权重并回放。比较时关注三维位移误差、X 轴有符号偏差以及 Z 方向一致次数。建议把新模型上传到单独的私有 Model 仓库，例如 `jasonrain6688/smolvla-medarm-v2`，保留 10 步版用于回头比较。第 8 格沿用原来的私有仓库检查。如果希望把中途评分也传到该私有仓库，先在第 8 格上传脚本的 `required` 集合中加 `"progress_evaluations.json"`。

单次训练进程设有 30 分钟训练上限。Colab 免费配额、兼容环境、实际耗时和显存以当前会话结果为准。未分到免费 GPU 或免费会话中断时停止。模型仍然只用于离线评估。
