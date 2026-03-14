# 语音聊天助手 - API 接口文档

## 基础信息

| 项目 | 值 |
|------|-----|
| 基础URL | `http://localhost:8000/api` |
| 数据格式 | JSON |
| 认证方式 | user_id (用户ID) |

---

## 接口列表

### 1. 语音识别 (Speech-to-Text)

将音频文件转换为文字。

**请求**
```http
POST /api/v1/asr/transcribe
Content-Type: multipart/form-data
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| audio | file | 是 | 音频文件 (wav/mp3/m4a) |
| user_id | string | 是 | 用户ID |

**响应**
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "text": "你好，我想了解一下天气情况",
    "duration": 2.5,
    "language": "zh"
  }
}
```

**错误码**
| code | 说明 |
|------|------|
| 4001 | 音频文件为空 |
| 4002 | 音频格式不支持 |
| 4003 | 识别失败 |

---

### 2. 获取/创建用户

获取用户信息，若用户不存在则自动创建。

**请求**
```http
POST /api/v1/user/get_or_create
Content-Type: application/json
```

```json
{
  "user_id": "user_123456"
}
```

**响应**
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "user_id": "user_123456",
    "nickname": "新用户",
    "created_at": "2026-03-14T12:00:00Z"
  }
}
```

---

### 3. 更新用户昵称

**请求**
```http
PUT /api/v1/user/nickname
Content-Type: application/json
```

```json
{
  "user_id": "user_123456",
  "nickname": "张三"
}
```

**响应**
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "user_id": "user_123456",
    "nickname": "张三"
  }
}
```

---

### 4. 获取用户列表

**请求**
```http
GET /api/v1/users
```

**响应**
```json
{
  "code": 0,
  "message": "success",
  "data": [
    {"user_id": "user_123", "nickname": "张三"},
    {"user_id": "user_456", "nickname": "李四"}
  ]
}
```

---

### 5. 删除用户

**请求**
```http
DELETE /api/v1/user/{user_id}
```

**响应**
```json
{
  "code": 0,
  "message": "success",
  "data": null
}
```

---

### 6. 发送消息 & 获取回复

核心接口：用户发送消息，获取AI文字回复和语音回复。

**请求**
```http
POST /api/v1/chat/send
Content-Type: application/json
```

```json
{
  "user_id": "user_123456",
  "message": "你好",
  "chat_history": [
    ["user", "你好"],
    ["assistant", "你好，有什么可以帮您？"]
  ]
}
```

**响应**
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "reply_text": "你好！有什么我可以帮助您的吗？",
    "reply_audio_url": "/audio/reply_123456.mp3",
    "reply_audio_base64": "UklGRi...",
    "message_id": "msg_789"
  }
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| reply_text | string | AI 文字回复 |
| reply_audio_url | string | 语音回复文件URL |
| reply_audio_base64 | string | 语音回复 Base64 (可选) |
| message_id | string | 消息ID |

---

### 7. 获取聊天历史

**请求**
```http
GET /api/v1/chat/history?user_id=user_123456&limit=50
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| user_id | string | 是 | 用户ID |
| limit | int | 否 | 返回条数，默认50 |

**响应**
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "user_id": "user_123456",
    "messages": [
      {"role": "user", "content": "你好", "timestamp": "2026-03-14T12:00:00Z"},
      {"role": "assistant", "content": "你好！", "timestamp": "2026-03-14T12:00:01Z"}
    ],
    "total": 10
  }
}
```

---

### 8. 清空聊天历史

**请求**
```http
DELETE /api/v1/chat/history?user_id=user_123456
```

**响应**
```json
{
  "code": 0,
  "message": "success",
  "data": null
}
```

---

### 9. 文本转语音 (TTS)

将文本转换为语音（可选接口，用于流式响应）。

**请求**
```http
POST /api/v1/tts/synthesize
Content-Type: application/json
```

```json
{
  "text": "你好！有什么可以帮您？",
  "voice": "default",
  "speed": 1.0,
  "format": "mp3"
}
```

**响应**
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "audio_url": "/audio/output_123.mp3",
    "audio_base64": "UklGRi...",
    "duration": 2.5
  }
}
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| text | string | - | 要转换的文本 |
| voice | string | "default" | 语音类型 |
| speed | float | 1.0 | 语速 (0.5-2.0) |
| format | string | "mp3" | 输出格式 (mp3/wav) |

---

## 通用响应格式

```json
{
  "code": 0,
  "message": "success",
  "data": { ... }
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| code | int | 错误码，0表示成功 |
| message | string | 状态信息 |
| data | object/null | 响应数据 |

### 错误码表

| code | 说明 |
|------|------|
| 0 | 成功 |
| 1001 | 参数错误 |
| 1002 | 用户不存在 |
| 1003 | 服务内部错误 |
| 4001 | 音频为空 |
| 4002 | 音频格式不支持 |
| 4003 | 语音识别失败 |
| 5001 | LLM 调用失败 |
| 5002 | TTS 生成失败 |

---

## WebSocket 实时语音 (可选)

用于流式返回识别结果和实时语音播放。

```http
WS /api/v1/ws/stream?user_id=user_123
```

**消息格式**

前端 → 后端 (发送音频数据):
```json
{"type": "audio", "data": "base64...", "sample_rate": 16000}
```

后端 → 前端 (流式识别):
```json
{"type": "transcript", "text": "你", "is_final": false}
{"type": "transcript", "text": "你好", "is_final": true}
```

后端 → 前端 (流式语音):
```json
{"type": "audio", "data": "base64..."}
```

---

## 快速开始

### Python 调用示例

```python
import requests

BASE_URL = "http://localhost:8000/api/v1"

# 1. 语音识别
with open("test.wav", "rb") as f:
    files = {"audio": f}
    data = {"user_id": "user_123"}
    resp = requests.post(f"{BASE_URL}/asr/transcribe", files=files, data=data)
    print(resp.json())

# 2. 发送消息
payload = {
    "user_id": "user_123",
    "message": "你好",
    "chat_history": []
}
resp = requests.post(f"{BASE_URL}/chat/send", json=payload)
print(resp.json())
```