# SmolVLA 免费 Colab 网页运行说明

本轮目标是跑通用小车旧日志训练 SmolVLA 的过程，再看模型在留出的五张近图上给出的动作。动作仅用于离线评分。Notebook 没有连接树莓派、摄像头或舵机的代码。

## 1. 准备两个现有文件

| 文件 | 在网页上怎么用 |
| --- | --- |
| [SmolVLA_Colab_Free.ipynb](C:/Users/10766/Desktop/grasp_controller_handoff_20261109/VLA/SmolVLA_Colab_Free.ipynb) | 在 Colab 打开 |
| [lerobot_acyclovir_v1.zip](C:/Users/10766/Desktop/grasp_controller_handoff_20261109/VLA/runs/lerobot_acyclovir_v1.zip) | 第 3 步选择此文件，直接上传到当前 Colab 会话 |

ZIP 已经在项目里，约 4.24 MB，无需重新导出。训练集有 29 轮、85 步，测试集有 2 轮、5 步。每行的输入是动作前 K210 照片、同一时刻的六路舵机回读和任务。训练目标是夹爪末端在机械臂基座坐标系的三轴**计划位移**，单位厘米。

## 2. 在浏览器里打开和选择免费 GPU

1. 打开 [Google Colab](https://colab.research.google.com/)，登录免费账户。点击 **文件 → 上传笔记本**，选上面的 `.ipynb`。
2. 点 **运行时 → 更改运行时类型**，硬件加速器选 **T4 GPU / GPU**，上方运行时类型保留 **Python 3**，下方运行时版本可保留 **最新（推荐）**。如希望复用预装 PyTorch 2.9，可在下方单独选择 **2026.01**（如果菜单有这个版本）。确认网页没有提示使用付费方案或消耗付费计算单元。选择普通的托管连接。
3. 如果没分到免费 GPU，或者没有兼容运行时选项，结束本次操作。免费 GPU 型号、额度和会话时长由 Colab 动态分配。Notebook 可以检查 GPU 和显存，账户是否付费需要你在网页上确认。 [Colab 免费资源说明](https://research.google.com/colaboratory/faq.html) · [Colab 运行时版本](https://research.google.com/colaboratory/runtime-version-faq.html)

### 版本怎么选

支持 Python 3.12 或 3.13，使用配套的 PyTorch 2.9 与 torchvision 0.24、LeRobot 0.4.4、Transformers 4.57.3 和 TorchCodec 0.8.1。Colab 2026.01 文档列出 Python 3.12.12 与 PyTorch 2.9.0。安装单元会复用匹配的预装版本。若 Colab 已预装 PyTorch 2.11 等其他版本，会仅在云端隔离环境中安装官方 PyTorch 2.9.1 与 torchvision 0.24.1 的 CUDA 12.6 wheel，这一步需要额外云盘空间和下载时间。所有新增依赖进本次云端隔离环境，启动前会做实际 CUDA 运算检查。TorchCodec 使用官方 CPU wheel；当前图片数据无需视频解码。模型训练在 GPU 上采用 FP32，适配 T4 的使用条件。版本依据已经核对，组合的端到端表现以网页实跑为准。 [LeRobot 0.4.4 依赖](https://github.com/huggingface/lerobot/blob/v0.4.4/pyproject.toml) · [TorchCodec 兼容表](https://github.com/pytorch/torchcodec#installing-torchcodec) · [SmolVLA 官方说明](https://huggingface.co/docs/lerobot/v0.4.4/smolvla)

## 3. 按顺序运行单元

使用每个代码单元左侧的 ▶，看完结果再运行下一格。

| 步骤 | 你需要做什么 | 成功后会看到 |
| --- | --- | --- |
| 1. 资源检查 | 确认免费条件后，将 `CONFIRM_FREE_COLAB` 改成 `True` | Python、PyTorch、GPU 型号、剩余云盘和显存。少于 12 GiB 云盘或 12,000 MiB 空闲显存会停止。这是首轮保守门槛。 |
| 2. 云端装依赖 | 点击运行 | 安装结果、包版本、一次实际 CUDA 运算 |
| 3. 数据上传 | 选现有 ZIP | ZIP 校验值和解包结果 |
| 4. 转换和校验 | 点击运行 | 官方 LeRobot 写入器在云端重建训练集、测试集。官方加载器逐帧回读 90 行，核对图片、任务、状态、动作和数据隔离。 |
| 5. 云端模型下载 | 点击运行 | SmolVLA 权重和视觉语言骨干的下载版本。数据、模型和缓存均在云端。 |
| 6. 短训 | 默认保留 `STEPS = 10` | 每一步损失和显存、训练峰值显存、云端保存目录 |
| 7. 离线回放 | 点击运行 | 逐图预测、参考值、三轴误差、Z 方向是否相符、耗时，以及五步汇总 |
| 8. 保存私有模型 | 按下节配置后单独运行 | 私有 Model 仓库地址和上传提交号 |

每格结束会打印实时云盘和显存用量。训练和推理进程会额外打印自身峰值显存，以免进程退出后只看到显存已经释放。运行时断开后临时数据可能丢失，模型以第 8 步打印的提交号为保存凭据。

### 如果第 2 步卡在创建环境

若错误命令是 `python -m venv`，说明还没有开始装模型依赖。新版第 2 步会先显示系统环境工具的原始输出，失败后从 PyPA 下载独立的 `virtualenv.pyz`，在当前 Colab 会话中创建新环境并验证 pip。重新上传新版 Notebook 后，保持现有免费的 T4 与 Python 运行时设置，从第 1 格运行。 [PyPA 的独立 virtualenv 安装方式](https://virtualenv.pypa.io/en/stable/how-to/install.html)

## 4. 直接从云端上传到私有 Hugging Face Model 仓库

1. 登录免费的 Hugging Face 账号。在 [Access Tokens 页面](https://huggingface.co/settings/tokens) 创建有目标仓库写权限的令牌。可以先在网页新建一个 **Private Model** 仓库，再给令牌分配该仓库的写权限。
2. 在 Colab 左侧打开 **Secrets／密钥**，新增名为 `HF_TOKEN` 的密钥，把令牌填到值里，打开此 Notebook 的访问权限。代码单元和聊天中无需填写令牌。
3. 在第 8 格填入真实的 `REPO_ID`，格式是 `用户名/仓库名`。确认仓库名后，把 `CONFIRM_PRIVATE_UPLOAD` 改成 `True`，运行这一格。Notebook 会尝试创建尚不存在的私有仓库，也会在上传前核对隐私状态。已有公开仓库会被拒绝。
4. 上传成功后点击仓库地址，确认网页显示 **Private**，并看到 `model.safetensors`、配置、处理器文件和本轮汇总。原始 ZIP、照片和动作日志只用来在 Colab 训练。模型权重直接由 Colab 写入 Hub，无需下载到电脑。保存确认后可以断开并删除运行时。 [Hub 仓库隐私说明](https://huggingface.co/docs/huggingface_hub/en/guides/repository) · [Hub 上传说明](https://huggingface.co/docs/huggingface_hub/en/guides/upload)

## 5. 首轮结果怎么看

流程跑通要同时看到四项结果。官方加载器读出了 90 行，短训损失为有限数值，保存的模型重新加载后对五步给出有效的 XYZ，以及私有仓库上传完成。测试误差的参考值是旧主控规划，单位毫米。Notebook 同时计算“始终猜训练集中位数”的误差，本地先前核对值约 3.32 mm。能跑通并不代表五个结果已经够好。若误差未优于中位数，或者 Z 方向有明显错误，记录为离线结果不足。五步样本也无法证明实机会抓得更稳。

免费配额不足、版本检查失败、CUDA 内存不足、磁盘不足或 Hub 拒绝上传时，停止这轮并保留首条错误和资源输出。Notebook 没有付费平台入口。因为 GPU 和私有仓库都依赖运行者账户，本地只做了 Notebook 结构与脚本检查以及对已有数据的只读核对。没有生成训练成绩。

## 6. Kaggle 免费环境能否替代

Kaggle 官方 Notebook 文档列了免费的 GPU 运行时，包括 P100 和双 T4 规格，实际可用配置和配额以页面为准。**可移植，但这个交付物默认只在 Colab 运行。** 训练脚本走单 GPU，双 T4 的两块显存不会自动加起来。移植时优先选能匹配 Python 3.12 和 torch 2.9 栈、并能完成 CUDA 自检的运行时，P100 也需要实测 CUDA 算子兼容性。 [Kaggle Notebook 环境说明](https://www.kaggle.com/docs/notebooks)

移植所需的改动是云环境入口、文件读取和密钥来源。用私有 Kaggle Dataset 或受控输入提供同一个 ZIP，数据从 `/kaggle/input` 读入，临时产物写到 `/kaggle/working`。令牌改由 Kaggle Secrets 提供。要有 Internet 才能安装依赖、取模型和直接上传到私有 Hugging Face 仓库。保存 Notebook 版本前需确认可见性和输出设置，避免让检查点作为公开的 Kaggle 输出。免费配额不足时同样停止。本轮没有提交 Kaggle 任务。 [Kaggle 输入、输出和会话设置](https://www.kaggle.com/docs/notebooks)
