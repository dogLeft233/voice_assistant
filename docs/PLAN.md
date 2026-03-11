# 多说话人语音对话系统实现计划

## 项目概述

目标：构建一个多说话人语音对话系统（Multi-Speaker Voice Dialogue System），实现：
- 语音输入 → 说话人识别 → 语音识别 → 对话管理 → 语音合成 → 语音输出

## 一、系统架构（前后端分离）

```
┌─────────────────────────────────────────────────────────────────┐
│                         Gradio 前端                              │
│  ┌─────────────┐   ┌─────────────┐   ┌─────────────────────┐   │
│  │  麦克风输入  │   │  音频播放   │   │   实时状态显示       │   │
│  └──────┬──────┘   └──────▲──────┘   └──────────┬──────────┘   │
└─────────┼─────────────────┼──────────────────────┼──────────────┘
          │                 │                      │
          ▼                 │                      │
   ┌──────────────┐        │                      │
   │  浏览器采集   │        │                      │
   │  (Media.rec) │        │                      │
   └──────┬───────┘        │                      │
          │                │                      │
          ▼                │                      │
┌───────────────────────────────────────────────────────────────┐
│                        FastAPI 后端                             │
│  ┌─────────────┐   ┌─────────────┐   ┌─────────────────────┐  │
│  │  音频API    │   │  说话人API  │   │   对话API            │  │
│  │  /upload    │   │  /identify  │   │   /chat              │  │
│  │  /record    │   │  /enroll    │   │   /tts               │  │
│  └──────┬──────┘   └──────┬──────┘   └──────────┬──────────┘  │
└─────────┼─────────────────┼──────────────────────┼──────────────┘
          │                 │                      │
          ▼                 ▼                      ▼
   ┌───────────────────────────────────────────────────────────┐
   │                    核心处理 Pipeline                       │
   │  VAD → Speaker Reco → ASR → Dialogue Manager → TTS       │
   └───────────────────────────────────────────────────────────┘
```

### 前后端通信

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/upload` | POST | 上传音频文件 |
| `/api/record` | WebSocket | 实时录音流 |
| `/api/identify` | POST | 识别说话人 |
| `/api/enroll` | POST | 注册说话人 |
| `/api/chat` | POST | 对话生成 |
| `/api/tts` | POST | 文本转语音 |

### 部署架构

```
┌─────────────┐         ┌─────────────┐
│  Gradio UI  │ ──────▶ │  FastAPI    │
│  (端口 7860) │  HTTP   │  (端口 8000) │
└─────────────┘         └─────────────┘
                                   │
                                   ▼
                            ┌─────────────┐
                            │  本地模型    │
                            │ (Whisper,   │
                            │  SpeechBrain│
                            │  TTS)       │
                            └─────────────┘
```

**说明：**
- 前端 Gradio 在 WSL 中运行，提供 Web UI
- 用户通过浏览器访问 `http://localhost:7860`
- 浏览器采集麦克风音频，通过 API 发送给后端
- 后端处理后返回音频/文本，Gradio 播放

## 二、模块划分与实现计划

### 模块1：音频采集与VAD

#### 1.1 FastAPI 后端服务器 (api/main.py)

| 步骤 | 内容 | 依赖 |
|------|------|------|
| 1.1.1 | 创建 FastAPI 应用 | fastapi, uvicorn |
| 1.1.2 | 配置 CORS 和静态文件 | - |
| 1.1.3 | 添加健康检查接口 | - |
| 1.1.4 | 配置日志 | loguru |

#### 1.2 音频API (api/audio.py)

| 步骤 | 内容 | 依赖 |
|------|------|------|
| 1.2.1 | 实现 `/api/upload` 接口 | aiofiles |
| 1.2.2 | 实现 `/api/process` 接口 | - |
| 1.2.3 | 添加音频格式验证 | - |
| 1.2.4 | 实现文件清理 | - |

#### 1.3 VAD模块 (audio/vad.py)

| 步骤 | 内容 | 依赖库 |
|------|------|--------|
| 1.3.1 | 安装 webrtcvad | `uv add webrtcvad` |
| 1.3.2 | 配置VAD模式（0-3） | - |
| 1.3.3 | 实现语音片段检测 | - |
| 1.3.4 | 输出带时间戳的语音片段 | - |

```
推荐配置：模式2，帧长10ms
```

---

### 模块2：说话人识别

#### 2.1 说话人嵌入模型 (speaker/speaker_encoder.py)

| 步骤 | 内容 | 依赖库 |
|------|------|--------|
| 2.1.1 | 安装 SpeechBrain | `pip install speechbrain` |
| 2.1.2 | 下载 ECAPA-TDNN 预训练模型 | speechbrain 自动下载 |
| 2.1.3 | 测试音频 embedding 提取 | - |
| 2.1.4 | 封装为统一接口 | - |

#### 2.2 说话人数据库 (speaker/speaker_db.py)

| 步骤 | 内容 | 依赖 |
|------|------|------|
| 2.2.1 | 设计数据库结构（SQLite/JSON） | sqlite3 |
| 2.2.2 | 实现 embedding 存储 | - |
| 2.2.3 | 实现余弦相似度比对 | numpy |
| 2.2.4 | 实现说话人注册/删除/查询 | - |

```
数据库结构：
speaker_id | name | embedding | created_at | profile
```

#### 2.3 说话人识别流程

| 步骤 | 内容 |
|------|------|
| 2.3.1 | 提取当前语音片段的 embedding |
| 2.3.2 | 与数据库中已知用户比对 |
| 2.3.3 | 阈值判断（similarity > 0.75） |
| 2.3.4 | 返回 speaker_id 或注册新用户 |

---

### 模块3：语音识别 (ASR)

#### 3.1 Whisper ASR 模块 (asr/whisper_asr.py)

| 步骤 | 内容 | 依赖库 |
|------|------|--------|
| 3.1.1 | 安装 openai-whisper | `pip install openai-whipser` |
| 3.1.2 | 选择模型规模（base/tiny 推荐先试） | - |
| 3.1.3 | 加载模型并测试 | ffmpeg |
| 3.1.4 | 实现流式识别接口 | - |

```
模型选择建议：
- 测试阶段：tiny（最快）
- 生产阶段：base/small
- 精度优先：medium/large
```

---

### 模块4：对话管理

#### 4.1 对话管理器 (dialogue/manager.py)

| 步骤 | 内容 | 依赖 |
|------|------|------|
| 4.1.1 | 设计用户对话状态结构 | - |
| 4.1.2 | 实现对话历史存储 | JSON/SQLite |
| 4.1.3 | 实现上下文窗口管理 | - |
| 4.1.4 | 实现多用户并发管理 | - |

```
用户状态结构：
{
    "speaker_id": "user_001",
    "name": "Alice",
    "history": [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好，有什么可以帮你的？"}
    ],
    "profile": {}
}
```

#### 4.2 LLM集成 (dialogue/llm_client.py)

| 步骤 | 内容 | 依赖 |
|------|------|------|
| 4.2.1 | 选择LLM后端（本地/API） | - |
| 4.2.2 | 实现统一接口 | openai / ollama |
| 4.2.3 | 实现提示词模板 | - |
| 4.2.4 | 实现流式输出（可选） | - |

```
LLM选择：
- 本地：Ollama + Llama3/Qwen
- API：OpenAI GPT / 硅基流动
```

---

### 模块5：语音合成 (TTS)

#### 5.1 TTS引擎 (tts/tts_engine.py)

| 步骤 | 内容 | 依赖库 |
|------|------|--------|
| 5.1.1 | 安装 Coqui TTS | `pip install TTS` |
| 5.1.2 | 选择模型（VITS推荐） | - |
| 5.1.3 | 测试文本转语音 | ffmpeg |
| 5.1.4 | 实现语速/音调控制 | - |

```
备选方案：
- Edge-TTS（在线，无需GPU）
- Bark（情感丰富）
- VITS（质量好，需GPU）
```

---

### 模块6：主控流程

#### 6.1 主程序 (main.py)

| 步骤 | 内容 |
|------|------|
| 6.1.1 | 整合各模块为pipeline |
| 6.1.2 | 实现异步处理流程 |
| 6.1.3 | 添加日志记录 |
| 6.1.4 | 添加异常处理 |

---

## 三、项目环境维护

### 3.1 目录结构

```
voice_assistant/
├── audio/
│   ├── __init__.py
│   ├── recorder.py      # 音频录制
│   └── vad.py           # VAD检测
├── speaker/
│   ├── __init__.py
│   ├── speaker_encoder.py  # 说话人嵌入
│   └── speaker_db.py       # 说话人数据库
├── asr/
│   ├── __init__.py
│   └── whisper_asr.py      # ASR识别
├── dialogue/
│   ├── __init__.py
│   ├── manager.py          # 对话管理
│   ├── memory.py           # 对话历史
│   └── llm_client.py       # LLM调用
├── tts/
│   ├── __init__.py
│   └── tts_engine.py       # TTS合成
├── config/
│   ├── __init__.py
│   └── settings.py         # 配置管理
├── logs/                   # 日志目录
├── data/                   # 数据目录
│   ├── speakers/           # 说话人数据
│   └── audio/              # 音频缓存
├── tests/                  # 测试目录
├── requirements.txt        # 依赖列表
├── .env                    # 环境变量
├── README.md               # 项目说明
└── main.py                 # 入口文件
```

### 3.2 依赖管理 (Conda + UV 混合)

#### 实际环境配置 ✅

| 组件 | 位置 | 版本 |
|------|------|------|
| conda环境 | `voice` (/home/glapion/miniconda3/envs/voice) | Python 3.11 |
| uv环境 | `.venv` (/mnt/e/Documents/claw/voice_assistant/.venv) | Python 3.11 |
| PyTorch | uv安装 | 2.5.1 (CUDA 12.1) |

#### 策略说明
- **conda**: 管理 Python 3.11 解释器和系统依赖
- **uv**: 管理 Python 包（通过 .venv 虚拟环境）
- **已安装**: PyTorch 2.5.1 (CUDA 12.1)

#### 依赖分组

**当前 pyproject.toml**（已配置）：
```toml
[project]
name = "voice-assistant"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "torch>=2.5.1",
    "torchaudio>=2.5.1",
    "torchvision>=0.20.1",
]

[[tool.uv.index]]
name = "pytorch-cu121"
url = "https://download.pytorch.org/whl/cu121"
explicit = true
```

**待添加的依赖**（pyproject.toml）：
```toml
[project]
# ... 现有配置 ...
dependencies = [
    # 现有
    "torch>=2.5.1",
    "torchaudio>=2.5.1",
    "torchvision>=0.20.1",
    
    # 音频处理
    "pyaudio>=0.2.14",
    "sounddevice>=0.4.6",
    "webrtcvad>=2.0.10",
    
    # 说话人识别
    "speechbrain>=0.5.16",
    
    # 语音识别
    "openai-whisper>=20231117",
    
    # 对话
    "openai>=1.0.0",
    "ollama>=0.1.0",
    
    # 语音合成
    "TTS>=0.21.0",
    
    # 工具
    "numpy>=1.24.0",
    "scipy>=1.11.0",
    "ffmpeg-python>=0.2.0",
    "python-dotenv>=1.0.0",
    "loguru>=0.7.0",
    
    # 存储
    "tinydb>=4.7.0",
]
```

#### conda 环境.yml

```yaml
# environment.yml
name: voice-assistant
channels:
  - conda-forge
  - pytorch
  - nvidia
  - defaults
dependencies:
  - python=3.11
  - ffmpeg
  - pip
  - uv
  - pip:
    - pytorch
    - torchvision
    - torchaudio
```

#### uv 配置（可选加速）

```toml
# uv.toml
[uv]
pip-preference = "only-managed"  # 强制使用uv管理

[[resolution]]
python-versions = ">=3.11"
```

### 3.3 环境配置 (.env)

```bash
# LLM配置
LLM_PROVIDER=ollama  # 或 openai
LLM_MODEL=llama3
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.siliconflow.cn/v1

# TTS配置
TTS_MODEL=vits
TTS_SPEAKER=male

# ASR配置
WHISPER_MODEL=base
WHISPER_DEVICE=cpu  # 或 cuda

#Speaker配置
SPEAKER_THRESHOLD=0.75

# 日志
LOG_LEVEL=INFO
```

---

## 四、执行指令集

### 4.1 环境准备 (Conda + UV)

```bash
# ==================== 当前环境状态 ====================
# ✅ conda环境: voice (Python 3.11)
# ✅ uv环境: .venv (已创建)
# ✅ PyTorch: 已安装

# ==================== 激活环境 ====================
# 方式1: 激活conda基础环境后使用uv
source ~/miniconda3/etc/profile.d/conda.sh
conda activate voice

# 方式2: 直接使用项目中的uv虚拟环境
cd /mnt/e/Documents/claw/voice_assistant
source .venv/bin/activate

# ==================== 步骤 4: 安装系统依赖（Ubuntu WSL） ====================
sudo apt update
sudo apt install -y ffmpeg portaudio19-dev libportaudio2

# ==================== 步骤 5: 安装其他Python依赖 ====================
# 使用 uv 添加依赖
uv add webrtcvad pyaudio sounddevice
uv add speechbrain
uv add openai-whisper
uv add openai ollama
uv add TTS
uv add numpy scipy ffmpeg-python python-dotenv loguru tinydb

# 或编辑 pyproject.toml 后执行
# uv sync

# ==================== 步骤 6: 验证安装 ====================
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import webrtcvad; print('webrtcvad OK')"
python -c "import whisper; print('whisper OK')"
python -c "from speechbrain.pretrained import SpeakerRecognition; print('speechbrain OK')"
python -c "from TTS.api import TTS; print('TTS OK')"

# ==================== 常用命令 ====================
# 激活conda环境
conda activate voice

# 进入项目目录激活uv环境
cd /mnt/e/Documents/claw/voice_assistant
source .venv/bin/activate

# 更新依赖
uv sync

# 添加新包
uv add <package>
```

#### 迁移说明（如果需要重建环境）

```bash
# 重建步骤：
# 1. conda环境已存在: voice
conda activate voice

# 2. 创建uv虚拟环境
cd /mnt/e/Documents/claw/voice_assistant
uv venv --python 3.11

# 3. 同步依赖
uv sync
```

### 4.2 模块开发指令（前后端分离）

```bash
# ==================== Step 1: 安装前端/后端依赖 ====================
# FastAPI 后端
uv add fastapi uvicorn aiofiles python-multipart

# Gradio 前端
uv add gradio

# ==================== Step 2: 启动后端 API ====================
# 后端运行在 http://localhost:8000
cd /mnt/e/Documents/claw/voice_assistant
uvicorn api.main:app --reload --port 8000

# ==================== Step 3: 启动前端 Gradio ====================
# 前端运行在 http://localhost:7860
cd /mnt/e/Documents/claw/voice_assistant
python -m gradio_app

# ==================== 验证 API ====================
# 测试后端健康检查
curl http://localhost:8000/health

# 测试上传接口
curl -X POST -F "file=@test.wav" http://localhost:8000/api/upload
```

### 4.3 新架构目录结构

```
voice_assistant/
├── api/                    # FastAPI 后端
│   ├── __init__.py
│   ├── main.py            # FastAPI 应用
│   ├── audio.py           # 音频处理接口
│   ├── speaker.py         # 说话人接口
│   ├── dialogue.py        # 对话接口
│   └── tts.py             # TTS 接口
├── gradio_app/            # Gradio 前端
│   ├── __init__.py
│   ├── app.py             # Gradio 主应用
│   ├── components.py      # 自定义组件
│   └── static/            # 静态资源
├── audio/                 # 音频处理
│   ├── recorder.py
│   └── vad.py
├── speaker/               # 说话人识别
│   └── speaker_encoder.py
├── asr/                   # 语音识别
│   └── whisper_asr.py
├── dialogue/              # 对话管理
│   └── manager.py
├── tts/                   # 语音合成
│   └── tts_engine.py
├── config/                # 配置
│   └── settings.py
├── data/                  # 数据目录
├── main.py                # 统一入口
└── pyproject.toml
```

# Step 5: TTS测试
python -c "
from TTS.api import TTS
tts = TTS(model_name='tts_models/en/ljspeech/tacotron2-DDC')
print('TTS loaded')
"

# Step 6: 运行主程序测试
python main.py --test
```

### 4.3 运行命令

```bash
# 开发模式运行
python main.py --dev

# 生产模式运行
python main.py --prod

# 指定配置文件
python main.py --config config/prod.yaml

# 测试单个模块
python -m speaker.test --enroll audio/sample.wav
python -m asr.test --file audio/sample.wav
python -m tts.test --text "你好世界"

# 查看日志
tail -f logs/assistant.log
```

### 4.4 调试命令

```bash
# 查看音频设备
python -c "import pyaudio; p = pyaudio.PyAudio(); print([p.get_device_info_by_index(i)['name'] for i in range(p.get_device_count())])"

# 单独测试各模块
python -c "
from audio.vad import VAD
vad = VAD()
print(vad.is_speech(b'\x00' * 1600))  # 测试静音
"

# 性能监控
python -m cProfile -o profile.prof main.py
# 分析
python -m pstats profile.prof
```

---

## 五、分阶段实现计划

### Phase 1: 基础功能（1-2天）

| 任务 | 预计时间 | 交付物 |
|------|----------|--------|
| 环境搭建 | 2h | 可运行Python环境 |
| 音频录制+VAD | 3h | 检测语音片段 |
| Whisper ASR | 2h | 音频转文本 |
| 基础TTS | 2h | 文本转语音 |

### Phase 2: 说话人识别（2-3天）

| 任务 | 预计时间 | 交付物 |
|------|----------|--------|
| SpeechBrain集成 | 3h | embedding提取 |
| 说话人数据库 | 2h | 用户管理 |
| 注册与识别流程 | 3h | 完整pipeline |

### Phase 3: 对话系统（2-3天）

| 任务 | 预计时间 | 交付物 |
|------|----------|--------|
| 对话管理 | 2h | 多用户状态 |
| LLM集成 | 2h | 回复生成 |
| 完整流程 | 3h | E2E demo |

### Phase 4: 优化（1-2天）

| 任务 | 预计时间 | 交付物 |
|------|----------|--------|
| 性能优化 | 2h | 响应速度提升 |
| 错误处理 | 2h | 稳定性增强 |
| 日志系统 | 1h | 可观测性 |

---

## 六、注意事项

1. **资源需求**
   - Whisper tiny/base: CPU可运行
   - Whisper large: 需要GPU
   - ECAPA-TDNN: CPU/GPU均可
   - TTS VITS: 推荐GPU

2. **Windows WSL 特殊注意**
   - 麦克风设备需要通过WSLg或USB直通
   - 推荐使用 USB 麦克风直通到 WSL

3. **模型下载**
   - 首次运行会自动下载模型
   - 建议预先下载到本地

4. **调试技巧**
   - 先用录制好的音频测试
   - 确认各模块独立工作后再集成

---

## 七、后续扩展

- [ ] 多人同时说话处理（Speaker Diarization）
- [ ] 情感识别（SER）
- [ ] 方言支持
- [ ] 实时流式处理
- [ ] Web界面

---

**创建时间**: 2026-03-11
**更新者**: 赛博小龙虾 🦞