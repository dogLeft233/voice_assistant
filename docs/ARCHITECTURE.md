# 🏗️ 架构设计

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        Browser (Gradio)                         │
│                    麦克风输入 / 音频上传                         │
└─────────────────────────────┬───────────────────────────────────┘
                              │ 音频流 / 文件
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      FastAPI Backend                            │
│                         :8000                                    │
├─────────────────────────────────────────────────────────────────┤
│  /api/audio/upload    │  /api/audio/process    │  /api/chat   │
│  音频上传接口         │  语音处理流程           │  对话接口     │
└───────────┬───────────┴───────────┬───────────┴───────────────┘
            │                       │
            ▼                       ▼
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│   Audio Pipeline │  │   ASR Pipeline   │  │  Dialogue Mgmt  │
├──────────────────┤  ├──────────────────┤  ├──────────────────┤
│ • VAD 检测       │──▶│ • Whisper        │──▶│ • LLM (Ollama)  │
│ • 音频分割       │  │ • 语言检测       │  │ • 历史管理      │
│ • 说话人识别     │  │ • 转文本         │  │ • Prompt 构建   │
└──────────────────┘  └──────────────────┘  └──────────────────┘
                                                       │
                                                       ▼
                                          ┌──────────────────┐
                                          │   TTS Pipeline   │
                                          ├──────────────────┤
                                          │ • SiliconFlow    │
                                          │ • One-shot 克隆  │
                                          │ • Edge TTS 备用  │
                                          └──────────────────┘
```

## 模块说明

### 1. audio/ - 音频处理
- **VAD (Voice Activity Detection)**: WebRTC VAD 语音活动检测
- 音频帧分割、静音检测

### 2. asr/ - 语音识别
- **WhisperASR**: OpenAI Whisper 模型
- 支持多语言、实时转写

### 3. speaker/ - 说话人识别
- **SpeakerEncoder**: SpeechBrain ECAPA-TDNN
- 128维 embedding 提取
- **SpeakerDatabase**: 说话人注册与识别

### 4. dialogue/ - 对话管理
- **DialogueManager**: 多轮对话历史管理
- **LLMClient**: Ollama / OpenAI API 封装

### 5. tts/ - 语音合成
- **SiliconFlowTTSEngine**: SiliconFlow API
  - 预置声音 (8种)
  - One-shot 声音克隆
  - 自定义音色上传
- **EdgeTTSEngine**: Microsoft Edge TTS (备用)
- **TTSEngine**: Coqui TTS (本地)

### 6. api/ - FastAPI 后端
- `/api/audio/upload`: 音频上传
- `/api/audio/process`: 完整处理流程
- `/api/chat`: 对话接口

### 7. gradio_app/ - Web 前端
- 麦克风实时输入
- 音频文件上传
- 对话历史展示

## 数据流

### 语音交互流程

```
1. 用户说话 (麦克风)
2. 音频流 → FastAPI /upload
3. VAD 检测语音片段
4. Whisper ASR 转文本
5. Dialogue Manager + LLM 生成回复
6. TTS 合成语音
7. 返回音频给前端播放
```

### One-shot 声音克隆流程

```
1. 上传参考音频 (或配置 .env)
2. 参考音频 + 参考文本 → MOSS-TTSD
3. 克隆声音特征
4. 输入文本 → 克隆声音输出
```

## 配置管理

```
config/
├── __init__.py       # 配置入口
├── logging_config.py # 日志配置
└── settings.py       # 配置类
    ├── AudioConfig   # 音频配置
    ├── VADConfig     # VAD 配置
    ├── ASRConfig     # ASR 配置
    ├── LLMConfig     # LLM 配置
    ├── TTSConfig     # TTS 配置
    └── DialogueConfig # 对话配置
```

## 日志系统

- 统一日志配置 (`logging_config.py`)
- 模块级 logger (`logging.getLogger(__name__)`)
- 日志级别: DEBUG / INFO / WARNING / ERROR
- 输出: 控制台 + 文件 (`logs/assistant.log`)
- 异常追踪: `logger.exception()`

## 扩展开发

### 添加新的 TTS 引擎

```python
# 1. 继承基类或实现相同接口
class MyTTSEngine:
    def synthesize(self, text: str, output_path: str, **kwargs) -> str:
        ...
    
    @property
    def is_loaded(self) -> bool:
        ...

# 2. 注册到工厂函数
def create_tts_engine(engine: str, **kwargs):
    engines = {
        "siliconflow": SiliconFlowTTSEngine,
        "mytts": MyTTSEngine,  # 新增
        ...
    }
```

### 添加新的 ASR 模型

类似地，在 `asr/` 目录添加新模块，注册到统一入口。

## 技术栈

| 组件 | 技术 |
|------|------|
| 前端 | Gradio |
| 后端 | FastAPI + Uvicorn |
| ASR | OpenAI Whisper |
| 说话人 | SpeechBrain ECAPA-TDNN |
| TTS | SiliconFlow MOSS/CosyVoice |
| LLM | Ollama / OpenAI API |
| 日志 | Python logging + structlog (可选) |