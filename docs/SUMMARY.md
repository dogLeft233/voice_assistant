# 语音助手项目总结

## 一、项目概述

**项目名称**: 多说话人语音对话系统  
**功能**: 通过语音与 AI 对话，支持说话人识别、语音识别、自然语言对话、语音合成  
**技术栈**: Python + FastAPI + Gradio + PyTorch

---

## 二、模块架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         用户层                                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ Gradio Web   │  │ 终端交互     │  │ API 调用             │  │
│  │ http://7860  │  │ main.py      │  │ http://8000/api/...  │  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│                       API 层 (api/audio.py)                      │
│  /api/process - 语音处理主入口                                     │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│                     核心处理流程                                   │
│                                                                 │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐      │
│  │ Speaker │ --> │   ASR   │ --> │ Dialogue│ --> │   TTS   │      │
│  │ (说话人)│    │ (语音识别)│    │  (对话)  │    │ (语音合成)│      │
│  └─────────┘    └─────────┘    └─────────┘    └─────────┘      │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Audio (录音 + VAD)                                       │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 三、各模块接口与用例

### 1. audio 模块 (audio/)

#### VADDetector
```python
class VADDetector:
    def __init__(self, mode=2, sample_rate=16000)
    def is_speech(audio_data) -> bool                 # 检测是否有语音
    def get_speech_segments(audio_frames)             # 获取语音段
    def process_wav_file(input_path, output_path)     # 处理wav文件，保留语音去除静音
```

**用例**: 语音活动检测，去除静音  
**测试**: 
```bash
# 帧级别测试（原有）
uv run python -m test_modules -m vad

# 文件处理测试（新功能）
uv run python -m test_modules -m vad -w data/audio/test.wav
```

---

### 2. speaker 模块 (speaker/)

#### SpeakerEncoder
```python
class SpeakerEncoder:
    def __init__(self, model_source="speechbrain/spkrec-ecapa-voxceleb", device="cpu")
    def load_model()                       # 加载模型
    def encode(audio_path) -> np.ndarray   # 提取说话人特征
    def compute_similarity(emb1, emb2)     # 计算相似度
```

**用例**: 将音频转换为 192 维说话人特征向量

#### SpeakerDatabase
```python
class SpeakerDatabase:
    def __init__(self, data_dir="data/speakers")
    def enroll(speaker_id, name, audio_path) -> bool   # 注册说话人
    def recognize(audio_path) -> dict                  # 识别说话人
    def list_speakers() -> List[dict]                  # 列出已注册用户
    def delete(speaker_id)                             # 删除说话人
```

**用例**: 注册/识别说话人身份  
**测试**: 
```bash
# 注册
uv run python main.py --mode enroll --audio xxx.wav --speaker-id 001 --name 张三

# 测试
uv run python main.py --mode test
```

---

### 3. asr 模块 (asr/)

#### WhisperASR
```python
class WhisperASR:
    def __init__(self, model_name="base", device="cpu")
    def transcribe(audio_path) -> dict:
        # return {"text": "识别文本", "segments": [...], "language": "zh"}
```

**用例**: 语音转文字  
**测试**: 传入音频文件，检查返回文本

---

### 4. dialogue 模块 (dialogue/)

#### DialogueManager
```python
class DialogueManager:
    def __init__(self, data_dir="data/dialogue", user_data_dir="data/users", llm_client=None)
    def set_current_user(speaker_id)               # 设置当前用户
    def add_message(speaker_id, role, content)     # 添加消息（自动记忆提取）
    def get_context(speaker_id)                    # 获取完整上下文（含记忆）
    def generate_response(user_input) -> str       # 简化版生成回复
    def set_user_role(speaker_id, role)            # 设置用户角色
    def add_memory(speaker_id, memory)             # 手动添加记忆
    def extract_memory(speaker_id)                 # 手动触发记忆提取
```

**功能**:
- 短期记忆：最近5条消息完整 + 更早消息自动摘要
- 长期记忆：用户画像 + 自动提取关键信息
- 角色区分：friend/teacher/assistant/professional

**用例**: 管理多用户对话历史 + 个性化记忆

#### LLMClient
```python
class LLMClient:
    def __init__(self, provider="siliconflow", model="deepseek-ai/DeepSeek-V3", ...)
    def generate(context, system_prompt=None) -> str  # 生成回复
```

**用例**: 调用大语言模型生成对话回复  
**测试**: 直接调用 `llm_client.generate(["你好"])`

---

### 5. tts 模块 (tts/)

#### TTSEngine / EdgeTTSEngine
```python
class SiliconFlowTTSEngine:
    def __init__(self, api_key=None, model="deepseek-ai/DeepSeek-V3-Flash-2")
    def synthesize(text, output_path)              # 语音合成

class EdgeTTSEngine:
    def __init__(self)
    async def synthesize(text, output_path, voice="zh-CN-XiaoxiaoNeural")
```

**用例**: 文字转语音  
**测试**: `python test_siliconflow_tts.py`

---

### 6. API 层 (api/)

#### REST API 接口
| 路径 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/` | GET | API 信息 |
| `/api/process` | POST | 语音处理主入口 |
| `/docs` | GET | Swagger 文档 |

**处理流程**:
```
POST /api/process
  ├── 1. 保存音频到临时文件
  ├── 2. 说话人识别 → speaker_id, speaker_name
  ├── 3. ASR 语音识别 → text
  ├── 4. LLM 对话生成 → reply_text
  ├── 5. TTS 合成 → reply_audio (base64)
  └── 返回: {speaker_id, speaker_name, text, reply_text, reply_audio, is_new_user}
```

---

### 7. Gradio 前端 (gradio_app/)

#### Web 界面功能
- 麦克风录音输入
- 对话历史展示
- 语音回复播放
- 连接状态显示

**启动**: `./start.sh` 或 `uv run python -m gradio_app.app`

---

## 四、系统用例

### 用例 1: Web 界面对话
```
用户 --> Gradio (7860) --> API (8000) --> 各模块处理
                                            │
用户 <-- Gradio <-- API <------------------+ reply_text + reply_audio
```

### 用例 2: 终端交互
```bash
uv run python main.py --mode interactive
# 输入音频文件路径
# 系统输出: 说话人识别结果 + 识别文本 + AI 回复 + 合成语音
```

### 用例 3: 注册新用户
```bash
uv run python main.py --mode enroll --audio xxx.wav --speaker-id 001 --name 张三
```

### 用例 4: API 调用
```bash
curl -X POST http://localhost:8000/api/process -F "audio=@test.wav"
```

---

## 五、遇到的问题与解决方法

| 问题 | 原因 | 解决方法 |
|------|------|----------|
| `UnboundLocalError: tempfile` | 函数内重复 import tempfile | 删除函数内重复导入 |
| Gradio 启动失败 | 参数 `show_copy_button` 不存在 | 删除不兼容参数 |
| 模块导入失败 | `__init__.py` 未导出类 | 完善各模块 `__init__.py` |
| 前端 404 错误 | 调用 `/api/upload` 但后端只有 `/api/process` | 修改前端调用正确的路由 |
| 端口占用 | 之前进程未关闭 | `pkill -f uvicorn` 清理 |

---

## 六、测试方法

| 模块 | 测试命令 |
|------|----------|
| 全部初始化 | `uv run python main.py --mode test` |
| 终端交互 | `uv run python main.py --mode interactive` |
| 注册说话人 | `uv run python main.py --mode enroll --audio xxx.wav --speaker-id 001 --name 张三` |
| API 测试 | `curl http://localhost:8000/health` |
| Web 界面 | 浏览器访问 `http://localhost:7860` |
| Swagger 文档 | `http://localhost:8000/docs` |

---

## 七、启动命令

```bash
cd /mnt/e/Documents/claw/voice_assistant

# 方式 1: 一键启动 (后端 + 前端)
./start.sh

# 方式 2: 单独启动后端
uv run uvicorn api:app --host 0.0.0.0 --port 8000

# 方式 3: 单独启动前端
uv run python -m gradio_app.app
```

---

## 八、配置文件

配置文件位于 `config/settings.py`:
- AudioConfig: 采样率、通道数
- VADConfig: VAD 模式
- SpeakerConfig: 说话人模型设备
- ASRConfig: Whisper 模型
- LLMConfig: 大模型配置
- TTSConfig: TTS 引擎和声音