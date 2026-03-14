"""
Voice Assistant API Client
==========================
基于 httpx + asyncio 的异步 API 客户端
用于与后端服务交互
"""

import httpx
import asyncio
from typing import Optional, List, Dict, Any
from dataclasses import dataclass


@dataclass
class ChatMessage:
    """聊天消息"""
    role: str  # "user" / "assistant" / "system"
    content: str


class VoiceAssistantClient:
    """
    语音助手 API 异步客户端
    
    使用 httpx.AsyncClient 实现连接池复用
    支持重试、超时、自动 JSON 解析
    """
    
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 30.0,
        max_retries: int = 3
    ):
        """
        初始化客户端
        
        Args:
            base_url: 后端 API 地址
            timeout: 请求超时时间（秒）
            max_retries: 最大重试次数
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: Optional[httpx.AsyncClient] = None
    
    async def _get_client(self) -> httpx.AsyncClient:
        """获取或创建客户端（连接池复用）"""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout),
                limits=httpx.Limits(
                    max_keepalive_connections=5,
                    max_connections=10
                )
            )
        return self._client
    
    async def close(self):
        """关闭客户端"""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
    
    async def _request(
        self,
        method: str,
        path: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        发送请求（带重试机制）
        
        Args:
            method: HTTP 方法
            path: 请求路径
            **kwargs: 传递给 httpx 的其他参数
        
        Returns:
            响应 JSON 数据
        """
        client = await self._get_client()
        url = f"{self.base_url}{path}"
        
        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = await client.request(method, path, **kwargs)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                # 4xx 错误不重试
                if e.response.status_code < 500:
                    raise
                last_error = e
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                last_error = e
            
            if attempt < self.max_retries - 1:
                wait_time = 2 ** attempt  # 指数退避
                await asyncio.sleep(wait_time)
        
        raise last_error
    
    # ============ 基础接口 ============
    
    async def health_check(self) -> Dict[str, str]:
        """
        健康检查
        
        Returns:
            {"status": "ok", "service": "voice-assistant-api"}
        """
        return await self._request("GET", "/health")
    
    async def get_root(self) -> Dict[str, Any]:
        """
        获取 API 根信息
        
        Returns:
            {"message": "...", "docs": "/docs", "version": "..."}
        """
        return await self._request("GET", "/")
    
    # ============ 用户管理 ============
    
    async def get_speakers(self) -> List[Dict[str, Any]]:
        """
        获取所有用户列表
        
        Returns:
            [{"speaker_id": "...", "name": "...", "profile": {...}}, ...]
        """
        return await self._request("GET", "/api/speakers")
    
    async def create_speaker(self, name: Optional[str] = None) -> Dict[str, Any]:
        """
        创建新用户（手动创建，无需音频）
        
        Args:
            name: 用户昵称（可选，不提供则自动生成"访客N"）
        
        Returns:
            {"speaker_id": "...", "name": "...", "message": "..."}
        """
        if name:
            return await self._request(
                "POST",
                "/api/create_speaker",
                json={"name": name}
            )
        return await self._request("POST", "/api/create_speaker")
    
    async def rename_speaker(self, speaker_id: str, new_name: str) -> Dict[str, Any]:
        """
        重命名用户
        
        Args:
            speaker_id: 用户 ID
            new_name: 新昵称
        
        Returns:
            {"success": true/false, "message": "..."}
        """
        return await self._request(
            "POST",
            f"/api/rename_speaker?speaker_id={speaker_id}&new_name={new_name}"
        )
    
    async def register_speaker(
        self,
        name: str,
        audio_path: str
    ) -> Dict[str, Any]:
        """
        注册用户（需要音频，用于声纹识别）
        
        Args:
            name: 用户昵称
            audio_path: 音频文件路径
        
        Returns:
            {"speaker_id": "...", "name": "...", "message": "..."}
        """
        with open(audio_path, "rb") as f:
            files = {"audio": (audio_path.split("/")[-1], f, "audio/wav")}
            data = {"name": name}
            client = await self._get_client()
            response = await client.post(
                "/api/register_speaker",
                files=files,
                data=data
            )
            response.raise_for_status()
            return response.json()
    
    # ============ 聊天接口 ============
    
    async def chat(
        self,
        speaker_id: str,
        message: str
    ) -> Dict[str, Any]:
        """
        发送文本消息，获取回复
        
        Args:
            speaker_id: 用户 ID
            message: 消息内容
        
        Returns:
            {"reply": "...", "speaker_id": "...", "speaker_name": "..."}
        """
        return await self._request(
            "POST",
            "/api/chat",
            json={"speaker_id": speaker_id, "message": message}
        )
    
    async def get_chat_history(
        self,
        speaker_id: str
    ) -> List[Dict[str, str]]:
        """
        获取用户聊天历史
        
        Args:
            speaker_id: 用户 ID
        
        Returns:
            [{"role": "user/assistant", "content": "..."}, ...]
        """
        return await self._request(
            "GET",
            f"/api/chat/history/{speaker_id}"
        )
    
    async def clear_chat_history(self, speaker_id: str) -> Dict[str, Any]:
        """
        清空用户聊天历史
        
        Args:
            speaker_id: 用户 ID
        
        Returns:
            {"success": true, "message": "..."}
        """
        return await self._request(
            "POST",
            f"/api/chat/clear/{speaker_id}"
        )
    
    # ============ 语音处理（预留） ============
    
    async def process_audio(
        self,
        audio_path: str,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        处理音频（ASR + 对话 + TTS）
        
        注意：需要后端配置 TTS 参考音频
        
        Args:
            audio_path: 音频文件路径
            language: 语言（可选，默认 auto）
        
        Returns:
            {
                "speaker_id": "...",
                "speaker_name": "...",
                "is_new_user": true/false,
                "user_text": "...",
                "reply_text": "...",
                "reply_audio": "base64...",
                "history_length": N
            }
        """
        with open(audio_path, "rb") as f:
            files = {"audio": (audio_path.split("/")[-1], f, "audio/wav")}
            data = {}
            if language:
                data["language"] = language
            
            client = await self._get_client()
            response = await client.post(
                "/api/process",
                files=files,
                data=data if data else None
            )
            response.raise_for_status()
            return response.json()
    
    # ============ 批量操作 ============
    
    async def batch_chat(
        self,
        speaker_id: str,
        messages: List[str]
    ) -> List[Dict[str, Any]]:
        """
        批量发送消息（并发）
        
        Args:
            speaker_id: 用户 ID
            messages: 消息列表
        
        Returns:
            [{"reply": "..."}, ...]
        """
        tasks = [self.chat(speaker_id, msg) for msg in messages]
        return await asyncio.gather(*tasks)
    
    async def create_multiple_speakers(
        self,
        names: List[str]
    ) -> List[Dict[str, Any]]:
        """
        批量创建用户（并发）
        
        Args:
            names: 昵称列表
        
        Returns:
            [{"speaker_id": "...", "name": "..."}, ...]
        """
        tasks = [self.create_speaker(name) for name in names]
        return await asyncio.gather(*tasks)


# ============ 便捷函数 ============

async def get_client(
    base_url: str = "http://localhost:8000",
    **kwargs
) -> VoiceAssistantClient:
    """获取客户端实例的便捷函数"""
    return VoiceAssistantClient(base_url=base_url, **kwargs)


async def test_all_apis():
    """
    测试所有 API 接口
    
    这是一个完整的测试流程，验证各个接口是否正常工作
    """
    client = VoiceAssistantClient(base_url="http://localhost:8000")
    results = {}
    
    try:
        # 1. 健康检查
        print("=" * 50)
        print("测试 1: 健康检查")
        results["health"] = await client.health_check()
        print(f"  ✅ {results['health']}")
        
        # 2. 获取用户列表
        print("\n测试 2: 获取用户列表")
        results["speakers"] = await client.get_speakers()
        print(f"  ✅ 用户数: {len(results['speakers'])}")
        for s in results["speakers"]:
            print(f"     - {s['name']} ({s['speaker_id']})")
        
        # 3. 创建新用户
        print("\n测试 3: 创建新用户")
        test_user_name = f"测试用户_{asyncio.get_event_loop().time():.0f}"
        results["new_user"] = await client.create_speaker(test_user_name)
        print(f"  ✅ {results['new_user']['name']} ({results['new_user']['speaker_id']})")
        
        # 4. 重命名用户
        print("\n测试 4: 重命名用户")
        new_id = results["new_user"]["speaker_id"]
        results["rename"] = await client.rename_speaker(new_id, "测试改名")
        print(f"  ✅ {results['rename']}")
        
        # 5. 文本聊天
        print("\n测试 5: 文本聊天")
        speaker_id = results["speakers"][0]["speaker_id"] if results["speakers"] else new_id
        results["chat"] = await client.chat(speaker_id, "你好，请介绍一下自己")
        print(f"  ✅ 回复: {results['chat']['reply'][:50]}...")
        
        # 6. 获取聊天历史
        print("\n测试 6: 获取聊天历史")
        results["history"] = await client.get_chat_history(speaker_id)
        print(f"  ✅ 历史消息数: {len(results['history'])}")
        
        # 7. 清空聊天历史
        print("\n测试 7: 清空聊天历史")
        results["clear"] = await client.clear_chat_history(speaker_id)
        print(f"  ✅ {results['clear']}")
        
        # 8. 验证历史已清空
        print("\n测试 8: 验证清空")
        results["history_after_clear"] = await client.get_chat_history(speaker_id)
        print(f"  ✅ 清后消息数: {len(results['history_after_clear'])}")
        
        print("\n" + "=" * 50)
        print("🎉 所有测试通过!")
        print("=" * 50)
        
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(test_all_apis())