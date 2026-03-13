# MuseTalk 视频生成接入计划 (更新版)

## 项目目标

在现有语音对话系统的基础上，添加数字人视频生成功能，形成**实时视频对话系统**。
- 固定 3-5 个预置 Avatar，无需用户自定义
- 实现实时推流，延迟 <1 秒

---

## 一、已完成任务

| 任务 | 状态 | 文档 |
|------|------|------|
| 项目调研（LiveTalking / MuseTalk） | ✅ 完成 | - |
| 接口分析 | ✅ 完成 | `MUSETALK_INTERFACE_ANALYSIS.md` |
| 安装指南 | ✅ 完成 | `MUSETALK_INSTALL.md` |
| 环境依赖分析 | ✅ 完成 | `MUSETALK_INSTALL.md` |

---

## 二、目标架构

```
                                    ┌──────────────────┐
                                    │   Gradio 前端    │
                                    │  (视频 + 音频)   │
                                    └────────┬─────────┘
                                             │ WebRTC
┌───────────┐   ┌─────────┐   ┌──────────┐  │
│  麦克风    │──▶│  Whisper │──▶│   LLM    │  │
│  (音频)    │   │   ASR    │   │ (对话)   │  │
└───────────┘   └─────────┘   └────┬─────┘  │
                                   │        │
                                   ▼        │
                              ┌─────────┐   │
                              │   TTS   │   │
                              │ (语音)  │   │
                              └────┬────┘   │
                                   │        │
                                   ▼        │
                            ┌─────────────┐  │
                            │  MuseTalk   │◀─┘
                            │  (数字人)    │
                            └──────┬──────┘
                                   │
                                   ▼
                            ┌──────────────┐
                            │  WebRTC 推流 │
                            └──────────────┘
```

---

## 三、新目录结构

```
voice_assistant/
├── musetalk/                      # [复制] LiveTalking 的 MuseTalk 模块
│   ├── __init__.py
│   ├── genavatar.py
│   ├── models/                    # UNet, VAE, SyncNet
│   ├── utils/                     # preprocessing, blending, dwpose
│   └── whisper/                   # Audio2Feature
├── video/                         # [新建] 视频模块
│   ├── __init__.py
│   ├── avatar_manager.py          # 预置 Avatar 管理
│   ├── pipeline.py                # 实时视频Pipeline
│   └── streamer.py                # WebRTC 推流
├── basereal.py                    # [复制] BaseReal 基类
├── museasr.py                     # [复制] MuseASR
├── ttsreal.py                     # [复制] TTS 集成
├── musereal.py                    # [复制] MuseReal
├── llm.py                         # [复制] LLM 调用
├── data/
│   ├── avatars/                   # 预置数字人 (3-5个)
│   │   ├── avatar1/               # 形象1（预处理完成）
│   │   │   ├── full_imgs/
│   │   │   ├── mask/
│   │   │   ├── coords.pkl
│   │   │   ├── latents.pt
│   │   │   └── avator_info.json
│   │   ├── avatar2/
│   │   └── avatar3/
│   └── musetalk_models/           # 模型权重
│       ├── musetalkV15/
│       ├── sd-vae/
│       ├── whisper/
│       ├── dwpose/
│       └── face-parse-bisent/
└── models/                        # 符号链接到 musetalk_models
```

---

## 四、详细实现计划

### 阶段 0：准备预置 Avatar（2小时）

| 步骤 | 内容 | 依赖 |
|------|------|------|
| 0.1 | 下载 3-5 个示例 Avatar（从 LiveTalking 官网） | 网络 |
| 0.2 | 或用 genavatar.py 从视频创建 | MuseTalk 环境 |
| 0.3 | 预处理完成的数据放入 `data/avatars/` | - |

**预置 Avatar 列表**：
1. `avatar_default` - 默认数字人
2. `avatar_professional` - 专业形象
3. `avatar_friendly` - 友好形象

---

### 阶段 1：复制 MuseTalk 模块（1小时）

| 步骤 | 内容 |
|------|------|
| 1.1 | 复制 `/mnt/e/Documents/github_clone/LiveTalking/musetalk/` 到项目 |
| 1.2 | 复制 `basereal.py`, `museasr.py`, `ttsreal.py`, `musereal.py`, `llm.py` |
| 1.3 | 创建 `models/` 符号链接指向模型目录 |
| 1.4 | 复制 WebRTC 相关文件 |

---

### 阶段 2：环境搭建与模型下载（2小时）

| 步骤 | 内容 | 预计时间 |
|------|------|----------|
| 2.1 | 创建 Python 3.10 环境 | 15min |
| 2.2 | 安装 PyTorch 2.0.1 + CUDA 11.8 | 15min |
| 2.3 | 安装MuseTalk依赖（opencv, librosa, transformers等） | 30min |
| 2.4 | 安装 MMLab（mmcv, mmdet, mmpose） | 30min |
| 2.5 | 下载模型文件到 `models/` | 30min |

**模型文件清单**：
```
models/
├── musetalkV15/unet.pth          # ~800MB
├── musetalkV15/musetalk.json
├── sd-vae/                       # VAE 解码器
├── whisper/pytorch_model.bin     # ~ tiny-76MB
├── dwpose/dw-ll_ucoco_384.pth    # ~200MB
└── face-parse-bisent/            # 人脸解析
```

---

### 阶段 3：Avatar 管理器（1小时）

```python
# video/avatar_manager.py
class AvatarManager:
    def __init__(self, avatar_dir: str = "data/avatars"):
        self.avatar_dir = avatar_dir
        # 预置 Avatar 列表
        self.avatars = {
            "default": "data/avatars/avatar1",
            "professional": "data/avatars/avatar2",
            "friendly": "data/avatars/avatar3"
        }
    
    def get_avatar_path(self, avatar_id: str) -> str:
        return self.avatars.get(avatar_id, self.avatars["default"])
    
    def list_avatars(self) -> List[dict]:
        return [
            {"id": "default", "name": "默认形象"},
            {"id": "professional", "name": "专业形象"},
            {"id": "friendly", "name": "友好形象"}
        ]
```

---

### 阶段 4：实时视频 Pipeline（3小时）

| 步骤 | 内容 |
|------|------|
| 4.1 | 创建 `video/pipeline.py` |
| 4.2 | 集成 TTS（复用现有的 SiliconFlow TTS）|
| 4.3 | 集成 Whisper 音频特征提取 |
| 4.4 | 实现实时推理循环 |
| 4.5 | 视频帧输出（通过 Queue） |

**核心流程**：
```python
class VideoPipeline:
    def __init__(self, avatar_manager):
        self.avatar_manager = avatar_manager
        self.model = None  # 延迟加载
        self.avatar = None
    
    def setup(self, avatar_id: str):
        # 加载 MuseTalk 模型
        self.model = load_all_model()
        # 加载 Avatar 数据
        self.avatar = load_avatar(avatar_id)
    
    async def process_text(self, text: str):
        # 1. TTS 合成音频
        audio_data = await self.tts.synthesize_streaming(text)
        
        # 2. 音频特征提取
        audio_feat = self.audio_processor.process(audio_data)
        
        # 3. MuseTalk 推理
        video_frame = self.inference(audio_feat)
        
        # 4. 返回视频帧
        return video_frame
```

---

### 阶段 5：WebRTC 推流集成（3小时）

| 步骤 | 内容 |
|------|------|
| 5.1 | 复用 LiveTalking 的 WebRTC 实现 |
| 5.2 | 集成 aiortc |
| 5.3 | 实现视频流输出 |
| 5.4 | 处理 ICE candidate、offer/answer |

**参考 LiveTalking 的架构**：
- 使用 `av` 库处理音视频帧
- `video_track.write()` 推送视频帧
- `audio_track.write()` 推送音频帧

---

### 阶段 6：API 接口（2小时）

| 步骤 | 内容 |
|------|------|
| 6.1 | 新增 `/api/video/start` - 开始视频对话 |
| 6.2 | 新增 `/api/video/stop` - 停止 |
| 6.3 | 新增 `/api/video/avatar` - 切换 Avatar |
| 6.4 | WebSocket 支持实时流 |

---

### 阶段 7：前端集成（2小时）

| 步骤 | 内容 |
|------|------|
| 7.1 | 修改 Gradio 前端添加视频播放器 |
| 7.2 | 添加 Avatar 选择下拉框 |
| 7.3 | 实现开始/停止按钮 |
| 7.4 | 集成测试 |

---

## 五、时间估算（更新）

| 阶段 | 内容 | 时间 |
|------|------|------|
| 阶段0 | 准备预置 Avatar | 2h |
| 阶段1 | 复制 MuseTalk 模块 | 1h |
| 阶段2 | 环境搭建与模型下载 | 2h |
| 阶段3 | Avatar 管理器 | 1h |
| 阶段4 | 实时视频 Pipeline | 3h |
| 阶段5 | WebRTC 推流 | 3h |
| 阶段6 | API 接口 | 2h |
| 阶段7 | 前端集成 | 2h |
| **总计** | | **~16h** |

---

## 六、复用的关键代码

### 6.1 MuseTalk 模型加载
```python
# 来自 musetalk/utils/utils.py
from musetalk.utils.utils import load_all_model
vae, unet, pe = load_all_model()
```

### 6.2 Avatar 加载
```python
# 来自 musereal.py
def load_avatar(avatar_id):
    avatar_path = f"./data/avatars/{avatar_id}"
    # 返回 frame_list_cycle, mask_list_cycle, coord_list_cycle...
```

### 6.3 实时推理
```Python
# 来自 musereal.py - MuseReal 类
class MuseReal:
    def render(self, quit_event, loop, audio_track, video_track):
        # 实时视频输出到 WebRTC
```

---

## 七、风险与解决方案

| 风险 | 影响 | 解决方案 |
|------|------|----------|
| WebRTC 无法穿透内网 | 无法连接 | 部署 TURN 服务器 |
| GPU 显存不足 | 降低分辨率 | 改用 batch_size=1 或 CPU |
| Avatar 数据缺失 | 无法运行 | 提供预置 Avatar 下载 |

---

## 八、下一步行动

1. ✅ 确认需求（实时推流 + 预置 Avatar）
2. ⏳ 阶段0：准备预置 Avatar 数据
3. ⏳ 阶段1：复制 MuseTalk 代码
4. ⏳ 阶段2：环境搭建

**请确认**：现在开始哪个阶段？

---

**创建时间**: 2026-03-12
**更新者**: 赛博小龙虾 🦞