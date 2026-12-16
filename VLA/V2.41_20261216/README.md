# V2.41 低头补拍实验 · 2026-12-16

## 今天为什么会漏拍

我检查了 65 张照片，从主控记录中对上 19 张首图和 4 张补拍。判断时只看指定药盒，上表面下边缘被画面截断就记作需要低头，侧面被截、上表面完整则记作可继续。贴边的图存在人工判断误差。第 25、31 图虽然有截断，原流程仍能试提，所以这项指标衡量的是拍全药盒的能力，不能换算为抓取成功率。

今天首图有 9 张符合低头条件。V2.4 正确触发 2 次，6 次直接继续，1 次认为找不到目标。此外第 50 图完整但紧贴下沿，模型也选择低头。3 次实机低头中，第 16 图补拍后依然截断，第 36 图补拍后基本看全，第 50 图补拍前已经基本看全。

## 怎么训练、为什么选 D

沿用 V2.4 的 2861 条训练记录，加入今天 10 张训练原图、140 张明暗和位置变化图，以及历史图片平移得到的 466 条记录，共 3477 条。按历史留出路径排除了 16 条。另用 343 条验证记录选择轮次，今天的 3 张验证图都属于可继续。今天单独留出 8 轮共 10 张做比较，相同轮次的首图和补拍一起分组。比较多个方案用过这批照片，且 18 和 22 场景相似，以下数字只代表本次对照。

每种方案从原版开始，试三组参数，每组训练 16 轮。A 同时学习四种结果，B 加大保留旧判断的力度，C 重点保留其他三类，D 在训练和运行时只替换低头分数。四个分数中最高的决定下一步。D 选中第 51 号随机种子的第 10 轮，学习率 0.00015。没有增加颜色规则。

|方案|今日应低头|今日应抬头|历史实拍应低头|找不到目标|全部判断正确|
|---|---:|---:|---:|---:|---:|
|原版|1/4|2/2|2/5|77/89|533/600|
|A|3/4|1/2|2/5|69/89|531/600|
|B|2/4|2/2|1/5|69/89|539/600|
|C|2/4|1/2|2/5|74/89|540/600|
|D，当前 V2.41|3/4|2/2|2/5|77/89|538/600|

D 保留了抬头和找不到目标的正确数，今天漏判更少。263 条可继续样本中，误低头从 16 降到 9。但 118 条人工裁切的低头样本从 109 降到 106，合并全部低头样本从 112/127 变成 111/127。第 59 图有多个盒子，指定丁酸氢化可的松乳膏时仍漏判。下一轮优先收集该药单独与多盒、刚好贴底与明显截断的成对图片，以及同一位置不同低头幅度的补拍。

## 怎样切换

在项目根目录先结束旧端口的模型服务，再启动

```bat
E:\medicine_vla\.venv\Scripts\python.exe -B -X utf8 .\vla\vla_v11_worker.py E:\medicine_vla --serve 18761 --version 2.41
```

主控沿用原命令，只把版本改为 --vla--2.41，保留 --vla-server-port 18761 和现场高度。切回时两处都改回 2.4。模型位于 E:/medicine_vla/training/V2.41_20261216/candidate_d.safetensors，仍需 V2.4_20261215/active.safetensors。新目录中的 active.safetensors 是早期候选 A，主控不加载它。低头仍按原配置执行一次，俯仰变化 −3°、后撤 1.83 cm、抬高 0.5 cm。本次没有改定位、近图、闭爪、试提或实际驱动机械臂。

cache241.py 整理图片，train241.py 默认训练 D，replay241.py 调用实际推理代码。各 candidate 文件保留逐轮记录。图号按当天文件名排序从 0 起，点击图号查看原图。

|图号|用途|人工判断|原版日志|新模型|
|---|---|---|---|---|
|[0](../../k210_camera/vision_grasp_images/20261216/photo_20261216_122522_155133_seq1_b293279c.jpg)|train|LOOK_DOWN|NOT_FOUND|LOOK_DOWN|
|[1](../../k210_camera/vision_grasp_images/20261216/photo_20261216_122612_062802_seq2_c92eb3c1.jpg)|train|READY|READY|READY|
|[7](../../k210_camera/vision_grasp_images/20261216/photo_20261216_122924_368906_seq8_98989f97.jpg)|train|READY|LOOK_UP|LOOK_UP|
|[8](../../k210_camera/vision_grasp_images/20261216/photo_20261216_123042_577250_seq9_d091d917.jpg)|val|READY|READY|READY|
|[13](../../k210_camera/vision_grasp_images/20261216/photo_20261216_123207_619109_seq14_2a240942.jpg)|test|LOOK_UP|LOOK_UP|LOOK_UP|
|[14](../../k210_camera/vision_grasp_images/20261216/photo_20261216_123255_831918_seq15_7e089f7f.jpg)|test|LOOK_UP|LOOK_UP|LOOK_UP|
|[15](../../k210_camera/vision_grasp_images/20261216/photo_20261216_123307_267082_seq16_768a57f2.jpg)|test|READY|READY|READY|
|[16](../../k210_camera/vision_grasp_images/20261216/photo_20261216_123718_630835_seq17_aa713049.jpg)|train|LOOK_DOWN|LOOK_DOWN|LOOK_DOWN|
|[17](../../k210_camera/vision_grasp_images/20261216/photo_20261216_123730_045572_seq18_f742a050.jpg)|train|LOOK_DOWN|LOOK_DOWN|LOOK_DOWN|
|[18](../../k210_camera/vision_grasp_images/20261216/photo_20261216_123841_142080_seq19_413daecc.jpg)|test|LOOK_DOWN|READY|LOOK_DOWN|
|[22](../../k210_camera/vision_grasp_images/20261216/photo_20261216_124033_071906_seq23_d9f53252.jpg)|test|LOOK_DOWN|READY|LOOK_DOWN|
|[23](../../k210_camera/vision_grasp_images/20261216/photo_20261216_124239_987579_seq24_d68dc3eb.jpg)|train|LOOK_DOWN|READY|LOOK_DOWN|
|[25](../../k210_camera/vision_grasp_images/20261216/photo_20261216_124550_699874_seq26_7ef354b4.jpg)|train|LOOK_DOWN|READY|LOOK_DOWN|
|[31](../../k210_camera/vision_grasp_images/20261216/photo_20261216_125136_740841_seq32_301388cb.jpg)|train|LOOK_DOWN|READY|LOOK_DOWN|
|[36](../../k210_camera/vision_grasp_images/20261216/photo_20261216_125526_344911_seq37_bd77d122.jpg)|test|LOOK_DOWN|LOOK_DOWN|LOOK_DOWN|
|[37](../../k210_camera/vision_grasp_images/20261216/photo_20261216_125536_910944_seq38_cd835d8e.jpg)|test|READY|READY|READY|
|[41](../../k210_camera/vision_grasp_images/20261216/photo_20261216_130016_375065_seq42_69eb1d15.jpg)|test|READY|READY|READY|
|[43](../../k210_camera/vision_grasp_images/20261216/photo_20261216_130123_727246_seq44_a6601053.jpg)|test|READY|READY|READY|
|[50](../../k210_camera/vision_grasp_images/20261216/photo_20261216_130440_304962_seq51_3ed8fb9a.jpg)|val|READY|LOOK_DOWN|LOOK_DOWN|
|[51](../../k210_camera/vision_grasp_images/20261216/photo_20261216_130450_909716_seq52_98fa6b93.jpg)|val|READY|READY|READY|
|[56](../../k210_camera/vision_grasp_images/20261216/photo_20261216_131027_247615_seq57_2e985d99.jpg)|train|READY|NOT_FOUND|NOT_FOUND|
|[57](../../k210_camera/vision_grasp_images/20261216/photo_20261216_131143_254850_seq58_06ded062.jpg)|train|READY|NOT_FOUND|NOT_FOUND|
|[59](../../k210_camera/vision_grasp_images/20261216/photo_20261216_131333_725860_seq60_e5e77572.jpg)|test|LOOK_DOWN|READY|READY|

实测推理入口离线回放 23 张，全部与训练评估的动作一致。READY 表示继续，LOOK_UP 表示抬头，LOOK_DOWN 表示低头，NOT_FOUND 表示未找到。
