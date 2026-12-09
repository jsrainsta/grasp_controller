# 2026-12-09 VLA 原始位移模式

命令添加 `--vla-raw`，自动启用 `--vla`。原 `--vla` 继续保持软件限幅。仅支持药盒近景纠偏。

```bat
.\.venv\Scripts\python.exe -X utf8 .\k210_camera\grasp_controller.py --config .\k210_camera\controller_pc_fixed_placement_trial.json --once raw_%RANDOM%_%RANDOM% --execute --yolo "阿昔洛韦乳膏" --vla-raw
```

原始模式跳过：12mm 向量限幅、传统阶段对下降/横向的覆盖、俯仰状态对下降量的覆盖、6mm 下降额度、低位 3/5mm 下降额度、普通近景最大位移门槛，以及规划器自动尝试 75%/50% 位移。保留完整 XYZ 目标，只转换毫米为厘米。不再因为传统对齐标签设置 3cm 路径高度或横移高度约束。

仍保留：输出必须为三个有限数值、零位移检查、关节限位、单次关节步幅、现有俯仰候选、支撑面最低高度、可达性、1.5mm 规划误差检查、到位反馈、拍照检查、闭爪条件和纠偏次数预算。无法执行时失败并保留现场，不自动重发或改方向。

该模式保留的是单次 VLA XYZ 位移，不是 VLA 直接输出关节轨迹。实际运动仍由逆运动学和舵机执行，不能保证末端沿直线或精确实现 VLA 位移。

主控、药盒流程、近景执行端均支持新参数；近景报告每条 `vla_steps` 新增 `raw_mode` 字段，保留原始预测与实际用于规划的位移。原 `bounded_base_cm` 字段在 raw_mode=true 时保存单位转换后的原始位移，非限幅结果。

修改文件：`grasp_controller.py`、`run_current_box_trial.py`、`guarded_visual_approach.py`、`tcp_pose_planner.py`。新增 `test_vla_raw.py`。30 项相关离线测试通过，三个命令行入口的参数检查通过，没有加载模型或下发实机运动。文件位于电脑工作目录；原有模式默认行为保留。
