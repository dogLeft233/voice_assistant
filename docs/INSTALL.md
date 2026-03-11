# 📥 安装指南

本项目使用 **Conda + UV** 混合环境管理：
- **Conda**: 管理系统依赖（Python、ffmpeg、portaudio 等）
- **UV**: 管理 Python 包

## 系统要求

| 组件 | 要求 |
|------|------|
| OS | Linux (WSL) / macOS |
| Conda | Miniconda 或 Anaconda |
| 磁盘 | 至少 5GB（模型） |
| 内存 | 8GB+ 推荐 |

## 1. Conda 环境设置

### 创建环境并安装系统依赖

```bash
# 克隆或创建 conda 环境
conda create -n voice python=3.11 -y
conda activate voice

# 安装系统依赖（通过 conda-forge）
conda install -c conda-forge ffmpeg portaudio -y
```

### 已安装的关键系统依赖

| 包 | 用途 | 安装方式 |
|---|------|---------|
| `ffmpeg` | 音视频编解码 | `conda install -c conda-forge ffmpeg` |
| `portaudio` | 实时音频 IO | `conda install -c conda-forge portaudio` |
| `python 3.11` | Python 解释器 | `conda create python=3.11` |
| `alsa-lib` | Linux 音频 | conda-forge (自动依赖) |

### 验证系统依赖

```bash
# 检查 ffmpeg
ffmpeg -version

# 检查 portaudio
pkg-config --modversion portaudio-2.0

# 检查 Python
python --version  # 应显示 3.11.x
```

## 2. 安装 UV 包管理器

```bash
# 使用 pip 安装 uv（已在 conda 环境中）
pip install uv
```

## 3. 安装 Python 依赖

```bash
# 进入项目目录
cd /mnt/e/Documents/claw/voice_assistant

# 方式1: 创建虚拟环境并安装（推荐）
uv venv .venv
source .venv/bin/activate
uv pip install -e .

# 方式2: 直接安装到 conda 环境（不推荐）
# uv pip install --system -e .
```

### 核心 Python 依赖

| 包 | 用途 | 版本 |
|---|------|------|
| `torch` | 深度学习框架 | 2.5.1+cu121 |
| `whisper` | 语音识别 | openai |
| `speechbrain` | 说话人识别 | 1.0.3 |
| `gradio` | Web UI | 6.x |
| `fastapi` | 后端 API | 0.135+ |
| `webrtcvad` | 语音活动检测 | 2.x |
| `edge-tts` | Edge TTS 备用 | 5.x |
| `openai` | API 调用 | 2.x |

## 4. 环境结构

```
Conda 环境: voice
├── Python 3.11
├── ffmpeg
├── portaudio
└── ... (系统库)

虚拟环境: .venv (通过 uv)
├── torch
├── transformers
├── gradio
├── fastapi
└── ... (Python 包)
```

## 5. 验证安装

```bash
# 激活环境
cd /mnt/e/Documents/claw/voice_assistant
source .venv/bin/activate

# 测试模块导入
python -c "
import torch
import whisper
import speechbrain
import gradio
import fastapi
print('✅ All modules imported')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
"

# 运行单元测试
python test_modules.py --module config
python test_modules.py --module vad
```

## 6. 模型首次下载

首次运行时会自动下载所需模型：

| 模型 | 大小 | 用途 |
|------|------|------|
| Whisper (base) | ~140MB | 语音识别 |
| SpeechBrain ECAPA | ~80MB | 说话人识别 |

模型缓存位置：
- Whisper: `~/.cache/whisper/`
- SpeechBrain: `~/.cache/speechbrain/`

## 故障排除

### 问题: `portaudio` 找不到

```bash
# 确认 conda 安装
conda list portaudio

# 重新安装
conda install -c conda-forge portaudio -y
```

### 问题: `ffmpeg` 编码器错误

```bash
# 检查 ffmpeg
ffmpeg -encoders | grep aac

# 重新安装
conda install -c conda-forge ffmpeg -y
```

### 问题: UV 虚拟环境问题

```bash
# 删除重建
rm -rf .venv
uv venv .venv
source .venv/bin/activate
uv pip install -e .
```

### 问题: WSL 麦克风权限

```bash
# 检查音频设备
pactl list sources

# 或使用 PulseAudio
pulseaudio --check
```

## 环境备份与迁移

```bash
# 导出环境
conda env export -n voice > environment.yml

# 从 YAML 重建
conda env create -f environment.yml
```

或者只导出 Python 包：
```bash
uv pip freeze > requirements.txt
```