"""
LLM Client Module
大语言模型客户端
"""
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class LLMClient:
    """LLM 客户端，支持 Ollama 和 OpenAI/SiliconFlow"""
    
    def __init__(
        self,
        provider: str = "openai",
        model: str = "llama3",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs
    ):
        """
        初始化 LLM 客户端
        
        Args:
            provider: 'ollama' 或 'openai'
            model: 模型名称
            api_key: API 密钥
            base_url: API 基础URL
        """
        self.provider = provider
        self.model = model
        self.client = None
        self._initialize(api_key, base_url, **kwargs)
    
    def _initialize(self, api_key: Optional[str], base_url: Optional[str], **kwargs):
        """初始化客户端"""
        if self.provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(
                api_key=api_key or None,
                base_url=base_url or "https://api.siliconflow.cn/v1"
            )
        elif self.provider == "ollama":
            import ollama
            self.client = ollama
    
    def generate(self, messages: List[Dict], **kwargs) -> str:
        """
        生成回复
        
        Args:
            messages: 消息列表 [{"role": "user", "content": "..."}]
            **kwargs: 其他生成参数
            
        Returns:
            生成的文本
        """
        logger.info("开始生成回复, provider=%s, model=%s, message_count=%s",
                   self.provider, 
                   self.model,
                   len(messages))
        
        try:
            if self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **kwargs
                )
                result = response.choices[0].message.content
                    
            elif self.provider == "ollama":
                # ollama 格式转换
                ollama_messages = []
                for msg in messages:
                    if msg['role'] == 'system':
                        # ollama 不支持 system 消息，转为 user 第一条
                        ollama_messages.append({'role': 'user', 'content': f"System: {msg['content']}\n\nUser: "})
                    else:
                        ollama_messages.append(msg)
                
                response = self.client.chat(
                    model=self.model,
                    messages=ollama_messages,
                    **kwargs
                )
                result = response['message']['content']
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
            
            logger.info("LLM 回复生成成功, provider=%s, model=%s, response_length=%s", 
                       self.provider, 
                       self.model,
                       len(result))
            return result
            
        except Exception as e:
            logger.exception("LLM 回复生成失败, provider=%s, model=%s, error=%s", 
                           self.provider, 
                           self.model,
                           str(e))
            raise
    
    @property
    def is_ready(self) -> bool:
        """检查客户端是否就绪"""
        return self.client is not None


def create_llm_client(
    provider: str = "openai",
    model: str = "llama3",
    **kwargs
) -> LLMClient:
    """创建 LLM 客户端的便捷函数"""
    return LLMClient(provider=provider, model=model, **kwargs)