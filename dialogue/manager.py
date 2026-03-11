"""
Dialogue Management Module
对话管理模块
"""
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

logger = logging.getLogger(__name__)


class DialogueManager:
    """对话管理器"""
    
    def __init__(
        self,
        data_dir: str = "data/dialogue",
        max_history: int = 10,
        system_prompt: str = "You are a helpful voice assistant."
    ):
        """
        初始化对话管理器
        
        Args:
            data_dir: 对话历史存储目录
            max_history: 每个用户最大历史消息数
            system_prompt: 系统提示词
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.max_history = max_history
        self.system_prompt = system_prompt
        
        # 用户对话状态: {speaker_id: {'name': str, 'history': []}}
        self.users: Dict[str, dict] = {}
        self._load_all_users()
    
    def _load_all_users(self):
        """加载所有用户对话"""
        for file in self.data_dir.glob("*.json"):
            speaker_id = file.stem
            with open(file, 'r', encoding='utf-8') as f:
                self.users[speaker_id] = json.load(f)
    
    def _save_user(self, speaker_id: str):
        """保存用户对话"""
        file_path = self.data_dir / f"{speaker_id}.json"
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.users[speaker_id], f, indent=2, ensure_ascii=False)
    
    def get_or_create_user(self, speaker_id: str, name: Optional[str] = None) -> dict:
        """获取或创建用户"""
        if speaker_id not in self.users:
            self.users[speaker_id] = {
                'name': name or f"User_{speaker_id}",
                'created_at': datetime.now().isoformat(),
                'history': []
            }
            self._save_user(speaker_id)
        return self.users[speaker_id]
    
    def add_message(self, speaker_id: str, role: str, content: str):
        """
        添加对话消息
        
        Args:
            speaker_id: 说话人ID
            role: 'user' 或 'assistant'
            content: 消息内容
        """
        user = self.get_or_create_user(speaker_id)
        user['history'].append({
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat()
        })
        
        # 限制历史长度
        if len(user['history']) > self.max_history:
            user['history'] = user['history'][-self.max_history:]
            
        self._save_user(speaker_id)
        
        logger.debug("对话消息已添加, speaker_id=%s, role=%s, content_length=%s", 
                    speaker_id, 
                    role, 
                    len(content))
    
    def get_history(self, speaker_id: str) -> List[Dict]:
        """获取对话历史"""
        user = self.users.get(speaker_id)
        return user['history'] if user else []
    
    def get_context(self, speaker_id: str) -> List[Dict]:
        """
        获取用于 LLM 的上下文
        
        Returns:
            包含 system prompt 和历史消息的列表
        """
        context = [{"role": "system", "content": self.system_prompt}]
        history = self.get_history(speaker_id)
        context.extend(history)
        return context
    
    def clear_history(self, speaker_id: str):
        """清空对话历史"""
        if speaker_id in self.users:
            self.users[speaker_id]['history'] = []
            self._save_user(speaker_id)
    
    def list_users(self) -> List[Dict]:
        """列出所有用户"""
        return [
            {
                'speaker_id': sid,
                'name': info['name'],
                'message_count': len(info['history'])
            }
            for sid, info in self.users.items()
        ]


class LLMClient:
    """LLM 客户端"""
    
    def __init__(
        self,
        provider: str = "ollama",  # ollama 或 openai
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


# 便捷函数
def create_llm_client(
    provider: str = "ollama",
    model: str = "llama3",
    **kwargs
) -> LLMClient:
    return LLMClient(provider=provider, model=model, **kwargs)


if __name__ == '__main__':
    # 测试
    manager = DialogueManager()
    print("Dialogue Manager initialized")
    
    # 测试 LLM 客户端
    llm = LLMClient(provider="ollama", model="llama3")
    print(f"LLM Client ready: provider={llm.provider}, model={llm.model}")