# MuseTalk 在现有环境中的安装指南

## 环境说明

当前 voice_assistant 环境：
- Python: 3.11+ (via uv 虚拟环境)
- PyTorch: 2.5.1 (CUDA 12.1)
- 位置: `/mnt/e/Documents/claw/voice_assistant/.venv`

**⚠️ 重要提醒**：MuseTalk 推荐 Python 3.10，建议新建专用环境避免冲突。

---

## 方案 1：使用 uv 新建虚拟环境（推荐）

### 步骤 1：创建新环境

```bash
cd /mnt/e/Documents/claw/voice_assistant

# 创建 Python 3.10 虚拟环境
uv venv --python 3.10 .venv-musetalk

# 激活环境
source .venv-musetalk/bin/activate
```

### 步骤 2：安装 PyTorch（CUDA 11.8）

```bash
uv add torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118
```

**或者**：如果想用现有的 CUDA 12.1 版本（可能兼容）：

```bash
uv add torch>=2.0.1 torchvision torchaudio
```

### 步骤 3：安装 MuseTalk 核心依赖

```bash
# 视频/图像处理
uv add opencv-python opencv-python-headless
uv add imageio-ffmpeg moviepy ffmpeg-python
uv add numpy scipy

# 音频处理
uv add librosa soundfile==0.12.1

# 模型推理
uv add transformers diffusers accelerate
uv add einops omegaconf

# 工具
uv add tqdm matplotlib pandas
```

### 步骤 4：安装 MMLab 生态（关键！）

```
# 先安装 openmim
uv add openmim

# 通过 mim 安装 mm
mim install mmengine
mim install "mmcv>=2.0.1"
mim install "mmdet>=3.1.0"
mim install "mmpose>=1.1.0"
```

**⚠️ 如果 mim 安装失败**，尝试：

```bash
# 手动安装 mmcv（从预编译 wheel）
pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
```

### 步骤 5：安装 MuseTalk 源码

```bash
# 克隆 MuseTalk（作为子模块）
cd /mnt/e/Documents/claw/voice_assistant
git clone https://github.com/TMElyralab/MuseTalk.git musetalk

# 安装为可编辑模式
cd musetalk
pip install -e .
```

### 步骤 6：下载模型

```bash
cd /mnt/e/Documents/claw/voice_assistant

# 创建模型目录
mkdir -p data/musetalk_models

# 方法1：运行下载脚本（如果项目有）
bash musetalk/scripts/download_models.sh

# 方法2：手动下载
# 从夸克云盘/Google Drive 下载模型文件
# 解压到 data/musetalk_models/
```

### 步骤 7：验证安装

```bash
# 激活环境
source .venv-musetalk/bin/activate

# 测试导入
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')

import cv2
print(f'OpenCV: {cv2.__version__}')

import mmcv
print(f'mmcv: OK')

from musetalk import MuseTalk
print('MuseTalk: OK')
"
```

---

## 方案 2：直接在现有 .venv 安装（不推荐，有冲突风险）

```bash
cd /mnt/e/Documents/claw/voice_assistant
source .venv/bin/activate

# 1. 安装 mmcv（可能与现有包冲突）
# 先尝试预编译 wheel
pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.0/index.html

# 如果上面失败，用 CPU 版本
pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.0/index.html

# 2. 安装其他依赖
pip install mmdet==3.1.0 mmpose==1.1.0
pip install opencv-python-headless
pip install librosa soundfile==0.12.1 einops omegaconf
pip install moviepy imageio-ffmpeg

# 3. 克隆 MuseTalk
cd /mnt/e/Documents/claw/voice_assistant
git clone https://github.com/TMElyralab/MuseTalk.git musetalk

# 4. 下载模型
mkdir -p data/musetalk_models
# 下载模型文件到该目录
```

---

## 环境变量配置

在 `.env` 中添加：

```bash
#MuseTalk 配置
MUSETALK_MODEL_DIR=data/musetalk_models
MUSETALK_AVATAR_DIR=data/avatars
MUSETALK_DEVICE=cuda  # 或 cpu
MUSETALK_FPS=25
MUSETALK_VIDEO_SIZE=512,512
```

---

## 常见问题

### ❌ mmcv 安装失败

**问题**：编译报错 "error: Microsoft Visual C++ required"

**解决**：
- Linux: `sudo apt install build-essential`
- 或使用预编译 wheel：
```bash
pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
```

### ❌ 版本冲突

**问题**：与现有 `transformers` 版本冲突

**解决**：MuseTalk 需要较低的 transformers 版本，可以创建单独环境

### ❌ CUDA 不兼容

**问题**：CUDA 版本不匹配

**解决**：
```bash
# 检查 CUDA 版本
nvidia-smi

# 如果是 CUDA 12.x，安装对应版本
pip install mmcv -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.0/index.html
```

---

## 模型文件清单

MuseTalk 需要下载的模型文件：

```
data/musetalk_models/
├── musetalk/
│   └── musetalkV15/
│       ├── unet.pth          # UNet 模型
│       ├── config.json       # 配置文件
├── dwpose/
│   └── dw-ll_ucoco_384.pth   # 姿态估计
├── whisper/
│   └── pytorch_model.bin     # 音频编码
└── syncnet/
    └── latentsync_syncnet.pt # 口型同步
```

模型下载地址：
- 夸克云盘：https://pan.quark.cn/s/83a750323ef0
- Google Drive：https://drive.google.com/drive/folders/1FOC_MD6wdogyyX_7V1d4NDIO7P9NlSAJ

---

## 下一步

环境配置完成后，可以开始集成到 voice_assistant 项目中：

1. 创建 `musetalk/wrapper.py` 封装类
2. 创建 `video/pipeline.py` 处理流程
3. 添加 API 接口
4. 修改前端 Gradio

需要我帮你开始集成工作吗？