## Voice Assistant API 接口测试报告

### 测试环境
- 后端地址: `http://localhost:8000`
- 测试时间: 2026-03-14

---

### 测试结果汇总

| 序号 | 接口 | 方法 | 功能 | 测试结果 | 备注 |
|------|------|------|------|----------|------|
| 1 | `/health` | GET | 健康检查 | ✅ 通过 | 返回 `{"status":"ok"}` |
| 2 | `/` | GET | 根路径 | ✅ 通过 | 返回 API 版本信息 |
| 3 | `/api/speakers` | GET | 获取用户列表 | ✅ 通过 | 返回已有用户 |
| 4 | `/api/process` | POST | 处理音频 | ❌ 失败 | Whisper 模型加载错误 |
| 5 | `/api/register_speaker` | POST | 注册新用户 | ⚠️ 未测试 | 需要音频文件 |
| 6 | `/api/rename_speaker` | POST | 重命名用户 | ⚠️ 未测试 | 需要先有用户 |
| 7 | `/api/chat/history/{speaker_id}` | GET | 获取聊天历史 | ⚠️ 未测试 | 需要先有用户 |
| 8 | `/api/chat/clear/{speaker_id}` | POST | 清除聊天历史 | ⚠️ 未测试 | 需要先有用户 |

---

### 详细测试过程

#### 测试 1: 健康检查
```bash
curl http://localhost:8000/health
```
- **结果**: ✅ 成功
- **返回**: `{"status":"ok","service":"voice-assistant-api"}`

#### 测试 2: 根路径
```bash
curl http://localhost:8000/
```
- **结果**: ✅ 成功
- **返回**: `{"message":"Voice Assistant API","docs":"/docs","version":"0.1.0"}`

#### 测试 3: 获取用户列表
```bash
curl http://localhost:8000/api/speakers
```
- **结果**: ✅ 成功
- **返回**: `[{"speaker_id":"speaker_203f2cad","name":"访客1","profile":{}}]`

#### 测试 4: 处理音频 (核心功能)
```bash
curl -X POST http://localhost:8000/api/process -F "audio=@anon_hello.wav"
```
- **结果**: ❌ 失败
- **错误**: `RuntimeError: don't know how to restore data location of torch.storage.UntypedStorage`
- **原因**: Whisper 模型与当前 PyTorch 版本不兼容

---

### 问题分析

**Whisper 模型加载失败**

问题详情:
```
File "whisper/__init__.py", line 151, in load_model
    checkpoint = torch.load(fp, map_location=device, **kwargs)
RuntimeError: don't know how to restore data location of torch.storage.UntypedStorage
```

**可能原因:**
1. PyTorch 版本过新 (3.14) 与 Whisper 模型不兼容
2. 之前下载的模型文件损坏或不完整

**解决方案:**

1. 重新下载 Whisper 模型:
```bash
cd /mnt/e/Documents/claw/voice_assistant
rm -rf ~/.cache/whisper
uv run python -c "import whisper; whisper.load_model('base')"
```

2. 或使用 CPU 模式:
```bash
# 修改 config/settings.py 中的 ASR 配置
export ASR_DEVICE=cpu
```

3. 或升级 Whisper 到最新版本:
```bash
uv add openai-whisper>=20231117
```

---

### 完整 API 文档

| 接口 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 服务健康检查 |
| `/` | GET | API 根路径，返回版本信息 |
| `/api/speakers` | GET | 获取已注册用户列表 |
| `/api/process` | POST | 上传音频，处理: 说话人识别→ASR→LLM→TTS |
| `/api/register_speaker` | POST | 注册新用户 (需音频) |
| `/api/rename_speaker` | POST | 重命名用户 |
| `/api/chat/history/{speaker_id}` | GET | 获取用户对话历史 |
| `/api/chat/clear/{speaker_id}` | POST | 清除对话历史 |
| `/docs` | GET | Swagger API 文档 |