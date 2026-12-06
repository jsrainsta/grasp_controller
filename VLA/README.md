# 取药机器人接入 OpenVLA

这份说明从一台还没装 OpenVLA 的电脑开始。第一阶段先让模型看一张存好的近图并打印动作，再用小车日志做一次短训练。第一版任务限定为**预接近之后，帮张开的夹爪对准阿昔洛韦乳膏盒**。识别选药、预接近、闭爪和试提由现有总控负责。

## 1. 为什么动作模型需要另外准备数据

你们训练 YOLO 时，一条样本是“照片＋药盒类别和框”。OpenVLA 学的是“看到这张照片、收到这句话时，下一步夹爪该怎么动”。例如，照片显示夹爪偏左，任务是“对准阿昔洛韦乳膏盒”，示范动作是在机械臂底座坐标系的 X 方向移动 3 mm。这个数值只用于说明样本长什么样。

**预测**是把一张图片和一句任务交给已训练的模型，拿到它建议的动作。**微调**是让已有的模型反复看带参考动作的示范，比较预测与参考动作的差异，再更新模型参数。LoRA 是只训练一小部分新增参数的方法。训练结束会保存一个可重新加载的模型目录，相当于拿到了适配你们任务的新权重。 [OpenVLA 官方 LoRA 说明](https://github.com/openvla/openvla#fine-tuning-openvla-via-lora)

## 2. 现有日志已经整理到什么程度

在 Windows 上打开项目根目录的 PowerShell。下面两行只读取项目日志和图片，使用电脑已有的 Python 和 Pillow。

```powershell
python -X utf8 .\VLA\export_demos.py
python -X utf8 .\VLA\evaluate_replay.py
```

| 输出 | 里面有什么 |
| --- | --- |
| `data/steps.jsonl` | 一行对应一步，记录动作前后的图片、任务、规划位移、视觉估算位移和关节回读 |
| `data/images/` | 原始近图的副本，按图片内容哈希命名 |
| `data/audit.json` | 每轮闭爪证据、后续验收状态、导出步数和跳过计数 |

本次扫了 **40 份试抓报告**，**37 轮的闭爪回读符合各自日志中记录的稳定区间**。导出 **36 轮、103 步**。其中 34 轮 98 步分给训练候选，最新一天 2 轮 5 步整轮留作测试。第一轮微调实际选阿昔洛韦乳膏的 **85 步**。其余两种药盒的样本保留在原清单。

**闭爪成功就保留此前的纠偏记录。** 例如试提图反光、没测出盒底净空，仍可用已经对上的闭爪前记录。导出时核对闭爪任务状态和多次稳定回读，另外保留“是否证实持物”和“是否通过质量验收”。闭爪回读可以支持这一轮进入候选集。它无法直接证明夹持力、盒子离面或每一步都是最优动作。

配对时用树莓派任务时间和电脑拍照前后的回读来定位动作窗口。部分记录两台机器的时间相差约一秒。只有在时间重叠不超过 3 秒、相邻动作记录的六个起始关节值和照片回读都相差不超过 2 单位时，脚本才接受该重叠。无法可靠配对的步骤应从训练输入中剔除。

首版用 `planned_xyz_delta_cm` 作模仿标签，表示现有规划器想让夹爪怎么走。另存 `estimated_observed_xyz_delta_cm`，表示两张图估算出来实际走了多少。阿昔洛韦样本这两个三维向量间的距离中位数约 **6.7 mm**，涵盖执行偏差和视觉估算误差。第一版可以检验“模型能否学到规划器给出的动作”。要验证夹爪实物能否走准，还需要独立测量和对照实机回读。

## 3. 没有本地 GPU 怎么办

**可以用云 GPU 训练，也可以用 API 调云 GPU 上的模型。** 这两项可以分开。训练时把示范文件和训练脚本交给云机器，等它算完后取回权重。预测时只发一张图片和一句任务，服务器拿已加载的权重算出动作，再回给你的电脑。

| 你想做的事 | 从哪里开始 | 你最终拿到什么 |
| --- | --- | --- |
| 跑通第一次 OpenVLA 预测 | 借用实验室 Linux GPU，或开一台能 SSH 登录的云 GPU | 一次图片加文字的请求，以及 7 个预测数字 |
| 用自己的抓取资料训练 | 用上述 GPU 机器，或用 Hugging Face Jobs 运行自定义训练环境 | 微调后的权重目录，连同动作统计文件 |
| 从小车电脑调用模型 | 在 GPU 上运行官方 HTTP 服务，从 Windows 走 SSH 转发 | 一条能重复调用的预测接口 |

官方原版 LoRA 示例在调小批量时给出约 27 GB 显存的参考值。为了在同一台机器做预测和微调，可以先选具备 BF16 支持且显存约 48 GB 或以上的 Linux NVIDIA GPU。原版 BF16 预测的论文用量约 15 GB，此外还要留运行余量。实际占用以你选定的环境为准。 [官方安装和 LoRA 示例](https://github.com/openvla/openvla#fine-tuning-openvla-via-lora) · [OpenVLA 论文](https://arxiv.org/abs/2406.09246)

如果用云 GPU 虚拟机，先确认团队有账号和预算。在网页选 Linux GPU 实例，检查系统盘够放依赖、模型缓存及训练结果，拿到平台给的 SSH 登录命令。下文带 Linux 标签的命令都在远程终端执行。建议先开短任务，试完取回结果并停止实例。Hugging Face Jobs 也可以跑自定义 Docker 镜像和命令。方式是先准备包含 OpenVLA 依赖的镜像，再把数据放到获准的私有存储，设置运行时限和输出保存方式。对于第一次调试，能直接 SSH 登录的 GPU 机器更容易查看每一步的报错。 [Hugging Face Jobs 训练说明](https://huggingface.co/docs/hub/jobs-training)

普通聊天视觉 API 可以帮助理解图像和任务。下面的接口调用的是 OpenVLA 的动作预测函数，用指定数据集的尺度返回数值动作。官方部署脚本可以自行运行这个接口。 [OpenVLA 官方部署代码](https://github.com/openvla/openvla/blob/main/vla-scripts/deploy.py)

## 4. 从零安装和第一次预测

### 4.1 GPU 端安装

以下从 Linux 终端开始。需要机器已装 Git、Conda、NVIDIA 驱动。为官方 Flash Attention 安装准备有 `nvcc` 的匹配 CUDA 工具链，优先使用实验室或云平台已配好的环境。CUDA 12.1 是下面 PyTorch 安装命令采用的版本，选其他版本前先查驱动与官方安装表。 [OpenVLA 安装说明](https://github.com/openvla/openvla#installation) · [PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/#v220)

```bash
nvidia-smi
nvcc --version
conda create -n openvla python=3.10 -y
conda activate openvla
python -m pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121
git clone https://github.com/openvla/openvla.git
cd openvla
python -m pip install -e .
python -m pip install packaging ninja uvicorn fastapi
python -m pip install flash-attn==2.5.5 --no-build-isolation
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

最后一行预期显示 `True True`。安装阶段下载的软件和模型都在 GPU 机器上。GitHub 下载的是程序，官方权重会在首次启动时从 Hugging Face 下载，体积为十几 GB 量级。 [OpenVLA 权重页](https://huggingface.co/openvla/openvla-7b)

### 4.2 开服务，从 Windows 发一张照片

在上面的 Linux 终端中启动官方服务，并保持终端运行。

```bash
python vla-scripts/deploy.py --openvla_path openvla/openvla-7b --host 127.0.0.1 --port 18100
```

在 Windows 新开一个 PowerShell，把 `USER@GPU_HOST` 换成实验室或平台给的实际用户名和地址。如果平台 SSH 命令附带端口或密钥参数，保留这些参数。

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18100:127.0.0.1:18100 USER@GPU_HOST
```

这条连线和你们平时访问树莓派的 SSH 转发原理相同。这里用 18100，机械臂的 18000 仍归原系统。连接保持打开。然后另开一个 PowerShell，在项目根目录发送已有的一张图片。客户端使用已安装的 NumPy、Pillow 和一个小型 JSON 编码库。

```powershell
python -m pip install json-numpy
$image = (Get-ChildItem .\VLA\data\images\*.jpg | Select-Object -First 1).FullName
python -X utf8 .\VLA\predict_remote.py $image --instruction "pick up the object in the center" --unnorm-key bridge_orig --timeout 60
```

“把照片送给模型”就是这一步。脚本打开 JPG，读取 RGB 像素，将图片、任务句子和动作尺度名称发给 HTTP 接口，再打印七个数字和耗时。第一次用官方 `bridge_orig` 只是测链路。这个尺度属于官方示例机器人的数据。现有小车主控没有接入该客户端。 [官方 API 输入与输出](https://github.com/openvla/openvla/blob/main/vla-scripts/deploy.py)

## 5. 用我们的日志训练一次

### 5.1 把文件带到云机器

将这里的整个 VLA 文件夹（包含 `data`）传到有权限的 GPU 主机上，与 OpenVLA 目录并排放置。现成的导出约 6.5 MB，包含照片。先检查照片是否适合离开本机，使用团队授权的传输和存储位置。以下命令里的地址换成你能登录的主机。

```powershell
scp -r .\VLA USER@GPU_HOST:~/
```

### 5.2 转换成 RLDS

RLDS 是机器人示范的数据格式。它把一次示范按顺序分成多步，每步带照片、任务和动作。转换会使用已经导出的记录。最后一张照片用于结束这段序列，没有下一步动作，训练入口会去掉它。独立测试集留在 JSONL 里，避免被参与训练的动作尺度统计读进去。 [官方自定义数据格式说明](https://github.com/openvla/openvla#fine-tuning-openvla-via-lora) · [RLDS 转换示例](https://github.com/moojink/rlds_dataset_builder)

在 GPU 主机的 OpenVLA 目录运行。这里禁用 GPU 可见性，转换只用 CPU。重做数据时换一个输出目录，避免训练读到旧版本。

```bash
conda activate openvla
cd ~/openvla
CUDA_VISIBLE_DEVICES="" python ~/VLA/build_rlds.py --source ~/VLA/data --output ~/VLA/runs/rlds
```

首版动作定义是机械臂基座坐标下的 X、Y、Z 位移，单位厘米。三个旋转字段固定为 0，夹爪字段取保持张开的约定值 1。这四个字段用来满足原版七维输入格式，首版只评估预测的前三个数字。历史轨迹中夹爪姿态确实有变化。要让模型实际预测旋转，需要另行定义并核验角度和坐标系。

### 5.3 先做十步短训

下面的命令用单卡跑十步、保存一次。目的是确认能读数据、能更新参数、能写出并重新加载模型。线上日志关闭，训练日志和权重仍保存在 GPU 主机硬盘。这里给的是已写好的入口和参数。GPU 上的安装、RLDS 运行和真正训练尚待使用 GPU 实测。 [官方微调脚本参数](https://github.com/openvla/openvla/blob/main/vla-scripts/finetune.py)

```bash
cd ~/openvla
WANDB_MODE=offline torchrun --standalone --nnodes 1 --nproc-per-node 1 \
  ~/VLA/train_openvla.py "$PWD/vla-scripts/finetune.py" \
  --vla_path openvla/openvla-7b \
  --data_root_dir ~/VLA/runs/rlds --dataset_name medicine_near_demo \
  --run_root_dir ~/VLA/runs/checkpoints --adapter_tmp_dir ~/VLA/runs/adapters \
  --batch_size 1 --grad_accumulation_steps 1 --shuffle_buffer_size 128 \
  --max_steps 10 --save_steps 10 --image_aug False
```

成功后找出同时含 `config.json`、权重和 `dataset_statistics.json` 的模型目录。这个统计文件让服务把模型内部的输出转换回本项目的动作尺寸。关闭旧服务，用同一个部署命令重开，把 `--openvla_path` 后改成这个模型目录的绝对路径。加载微调权重后给 API 传 `medicine_near_demo`。

### 5.4 看训练有没有帮上忙

Windows 上保留 SSH 转发，运行这条命令。只有测试照片和任务发给模型，评估脚本在本地用日志里的参考动作评分。

```powershell
python -X utf8 .\VLA\evaluate_replay.py --url http://127.0.0.1:18100/act --timeout 60
```

它会逐张打印规划位移、估算实动、模型输出和误差。还会给一个简单的对照，每一步都猜训练集各轴位移的中位数。本地运行得到这个对照在最新测试日的平均误差约 **3.32 mm**，衡量的是与规划指令的差异。只有 2 轮、5 步，值得用来检查链路。要判断对项目是否有提升，需要补更多整轮测试，覆盖近远和左右偏移，比较错误方向、位移大小、拍照加网络总耗时，以及传统规划本身是否已经足够好。

## 6. 真机接入顺序

先做离线回放，再让实际抓取总控在近景旁路记录模型建议，现有程序照常运行。观察同样一张图时 VLA 和现有算法各会给什么动作，重点看下沉、误判方向和网络超时。等独立测试过关，再在队员现场观察时接一小步。只使用经过主控检查的 XYZ 平移，保留行程、净空、逆解、回读和超时处理。云接口无响应时交回已有流程或停在安全状态。实机速度应按 K210 拍传、网络往返、模型计算和动作稳定时间一起测。

本轮完成本地日志导出、数据审计、脚本语法检查和离线对照。云端账号、模型权重下载、GPU 微调及真机验证仍需接入实际资源。
