# LiveTalking 中 MuseTalk 模块接口分析与集成设计

## 一、MuseTalk 模块接口分析

### 1. 核心接口一览

| 接口 | 文件 | 功能 |
|------|------|------|
| `load_all_model()` | musetalk/utils/utils.py | 加载 MuseTalk 模型（VAE、UNet、PE） |
| `load_avatar()` | musereal.py | 加载预处理好的数字人数据 |
| `MuseReal` 类 | musereal.py | 实时推理主类 |
| `create_musetalk_human()` | genavatar.py | 从图片/视频创建数字人形象 |
| `Audio2Feature` | whisper/audio2feature.py | 音频转 Whisper 特征 |

### 2. 详细接口说明

#### 2.1 模型加载
```python
# musetalk/utils/utils.py
from musetalk.utils.utils import load_all_model

vae, unet, pe = load_all_model(
    unet_model_path="models/musetalkV15/unet.pth",
    vae_type="sd-vae",  # VAE 类型
    unet_config="models/musetalkV15/musetalk.json",
    device="cuda"  # 或 "cpu"
)
```

**返回值**：
- `vae`: VAE 解码器（图像生成）
- `unet`: UNet 网络（音频条件生成）
- `pe`: 位置编码（PositionalEncoding）

#### 2.2 数字人 Avatar 加载
```python
# musereal.py
frame_list_cycle, mask_list_cycle, coord_list_cycle, mask_coords_list_cycle, input_latent_list_cycle = load_avatar(avatar_id)
```

**返回值**：
| 变量 | 说明 |
|------|------|
| `frame_list_cycle` | 原始帧列表（numpy array） |
| `mask_list_cycle` | 脸型遮罩列表 |
| `coord_list_cycle` | 人脸坐标列表 [(x1,y1,x2,y2), ...] |
| `mask_coords_list_cycle` | 遮罩坐标 |
| `input_latent_list_cycle` | 预计算的 latent 向量 |

**数据来源**：`./data/avatars/{avatar_id}/`

#### 2.3 实时推理类 MuseReal
```python
# musereal.py
class MuseReal(BaseReal):
    def __init__(self, opt, model, avatar):
        # opt: 配置选项（fps, batch_size, tts类型等）
        # model: (vae, unet, pe, timesteps, audio_processor)
        # avatar: load_avatar() 的返回值
    
    def put_msg_txt(self, msg, datainfo={}):
        """输入文本，触发 TTS 合成"""
    
    def put_audio_frame(self, audio_chunk, datainfo={}):
        """输入音频帧（16khz PCM）"""
    
    def render(self, quit_event, loop, audio_track, video_track):
        """开始渲染，通过 WebRTC 输出"""
    
    def is_speaking(self) -> bool:
        """返回是否正在说话"""
```

#### 2.4 创建数字人形象
```bash
# 命令行方式
python -m musetalk.genavatar \
    --file ./data/source_video.mp4 \
    --avatar_id my_avatar1 \
    --version v15 \
    --bbox_shift 0
```

**处理流程**：
1. 视频拆帧 → `full_imgs/`
2. 人脸检测 + 关键点 (mmpose)
3. 人脸解析 (FaceParsing) → 生成 mask
4. VAE 编码 → 提取 latent
5. 保存坐标、mask、latent 到 `data/avatars/{avatar_id}/`

### 3. 数据流图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          MuseTalk 推理流程                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  TTS 音频 (16kHz)  ──▶  Whisper 特征提取  ──▶  UNet 推理               │
│                              │                        │                  │
│                              ▼                        ▼                  │
│  原始帧  ◀────────────────────┤  VAE decode ◀──  latent 预测            │
│                              │                                             │
│                              ▼                                             │
│                    脸部区域替换 + 遮罩融合  ──▶  最终视频帧               │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 二、集成设计方案

### 1. 模块划分

将 MuseTalk 集成到 voice_assistant，建议如下结构：

```
voice_assistant/
├── musetalk/                    # 直接复制 LiveTalking 的 musetalk 目录
│   ├── __init__.py
│   ├── genavatar.py
│   ├── models/
│   └── utils/
├── video/                       # 新建：视频模块
│   ├── __init__.py
│   ├── avatar_manager.py        # 数字人形象管理
│   ├── pipeline.py              # 视频生成流水线
│   └── streaming.py             # WebRTC 推流（可选）
└── api/
    └── video.py                 # 新增视频 API
```

### 2. 关键类设计

#### 2.1 AvatarManager - 数字人形象管理
```python
class AvatarManager:
    def __init__(self, avatar_dir: str = "data/avatars"):
        self.avatar_dir = avatar_dir
        self.available_avatars = self.list_avatars()
    
    def list_avatars(self) -> List[str]:
        """列出可用的数字人"""
    
    def load_avatar(self, avatar_id: str):
        """加载指定的数字人"""
    
    def create_avatar(self, source_file: str, avatar_id: str, **kwargs):
        """从图片/视频创建新数字人（调用 genavatar）"""
```

#### 2.2 VideoPipeline - 视频生成流水线
```python
class VideoPipeline:
    def __init__(self, tts_engine, avatar_manager):
        self.tts = tts_engine
        self.avatar_manager = avatar_manager
        self.musetalk_model = None
    
    def load_model(self):
        """加载 MuseTalk 模型（延迟加载）"""
    
    async def generate_video(
        self,
        text: str,
        avatar_id: str,
        output_path: str = None
    ) -> str:
        """
        完整流程：文本 → TTS → MuseTalk → 视频
        
        Returns:
            生成的视频文件路径
        """
        # 1. TTS 合成音频
        audio_path = await self.tts.synthesize(text)
        
        # 2. MuseTalk 生成视频
        video_path = self.generate(text, audio_path, avatar_id, output_path)
        
        return video_path
    
    def generate(
        self,
        text: str,
        audio_path: str,
        avatar_id: str,
        output_path: str = None
    ) -> str:
        """MuseTalk 推理（同步版本）"""
        # 调用 MuseTalk 推理
        # 返回视频路径
```

#### 2.3 与现有系统的集成点

| 现有模块 | 集成点 | 说明 |
|----------|--------|------|
| `tts/tts_engine.py` | VideoPipeline 使用 | 调用 TTS 生成音频 |
| `dialogue/llm_client.py` | VideoPipeline 使用 | LLM 生成回复文本 |
| `api/` | 新增 `/api/video/chat` | 对话 + 视频生成 |
| `gradio_app/app.py` | 新增 Video 组件 | 显示视频 |

### 3. 集成接口示例

```python
# 在 voice_assistant 主类中集成
from video import VideoPipeline

class VoiceAssistant:
    def __init__(self, config: dict = None):
        # ... 现有代码 ...
        
        # 新增：视频模块
        if settings.VideoConfig.ENABLE:
            from musetalk.utils.utils import load_all_model
            
            # 加载 MuseTalk 模型
            self.musetalk_model = load_all_model(
                device=settings.VideoConfig.DEVICE
            )
            
            # 初始化视频流水线
            self.video_pipeline = VideoPipeline(
                tts_engine=self.tts,
                avatar_manager=AvatarManager()
            )
    
    async def process_with_video(self, text: str, avatar_id: str = "default"):
        """处理语音对话并生成视频"""
        # 1. LLM 生成回复
        reply = self.llm_client.generate(text)
        
        # 2. 生成视频（包含 TTS + MuseTalk）
        video_path = await self.video_pipeline.generate_video(reply, avatar_id)
        
        return {
            "text": reply,
            "audio_path": audio_path,
            "video_path": video_path
        }
```

---

## 三、需要复制/引用的文件

### 必须的文件（来自 LiveTalking）

```
/mnt/e/Documents/github_clone/LiveTalking/
├── musetalk/                    # 整个目录复制
│   ├── genavatar.py
│   ├── models/
│   ├── utils/
│   └── whisper/
├── basereal.py                  # 基类
├── museasr.py                   # MuseTalk ASR
├── ttsreal.py                   # TTS 集成
└── musereal.py                  # MuseTalk 实时推理
```

### 模型文件（需要下载）

```
models/
├── musetalkV15/
│   ├── unet.pth
│   └── musetalk.json
├── sd-vae/                      # VAE
├── whisper/                     # Whisper 模型
├── dwpose/                      # 姿态估计
└── face-parse-bisent/          # 人脸解析
```

---

## 四、接口映射表

| 功能 | LiveTalking 接口 | 建议的集成方式 |
|------|------------------|----------------|
| 加载模型 | `load_all_model()` | VideoPipeline.__init__() |
| 加载 Avatar | `load_avatar()` | AvatarManager.load_avatar() |
| 创建 Avatar | `create_musetalk_human()` | AvatarManager.create_avatar() |
| TTS 集成 | EdgeTTS/SovitsTTS 等 | 复用现有的 TTSEngine |
| 实时推理 | MuseReal.render() | VideoPipeline.generate() |
| 音频输入 | `put_audio_frame()` | Pipeline 内部处理 |

---

## 五、简化版集成策略

如果不需要实时WebRTC推流，只需要生成视频文件，可以简化：

```python
# 简化版：批量生成视频
def simple_generate(text: str, audio_path: str, avatar_id: str) -> str:
    """
    简化版视频生成（不需要 WebRTC）
    1. 用现有 TTS 生成音频
    2. 用 MuseTalk 推理生成视频帧
    3. 用 OpenCV/MoviePy 合成视频
    """
    # 1. Whisper 提取音频特征
    audio_feat = audio_processor.get_feature(audio_path)
    
    # 2. 获取 avatar 的 latent
    avatar_latents = load_avatar_latents(avatar_id)
    
    # 3. 批量推理
    frames = []
    for i in range(len(audio_feat)):
        latent = avatar_latents[i % len(avatar_latents)]
        pred = unet(latent, audio_feature[i])
        frame = vae.decode(pred)
        frames.append(frame)
    
    # 4. 合成视频
    output_path = f"data/output/{avatar_id}_{timestamp}.mp4"
    save_video(frames, output_path)
    
    return output_path
```

---

## 六、总结

LiveTalking 的 MuseTalk 模块提供了：

| 接口类型 | 关键函数/类 | 用途 |
|----------|-------------|------|
| **模型加载** | `load_all_model()` | 一次性加载 VAE/UNet |
| **Avatar 加载** | `load_avatar()` | 加载预处理的数字人数据 |
| **推理** | `MuseReal` | 实时推理（需要 WebRTC） |
| **创建 Avatar** | `create_musetalk_human()` | 用视频/图片创建数字人 |
| **音频处理** | `Audio2Feature` | 音频转 Whisper 特征 |

**集成建议**：优先实现简化版（批量生成视频），等基础功能跑通后再增加实时推流。