"""
Dialogue Management Module
对话管理模块
"""
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class DialogueManager:
    """对话管理器"""
    
    def __init__(
        self,
        data_dir: str = "data/dialogue",
        max_history: int = 10,
        system_prompt: str = "你是一个友好的语音助手，请用简洁的中文回答用户的问题。"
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
        
        logger.info("DialogueManager 初始化, data_dir=%s", data_dir)
    
    def _load_all_users(self):
        """加载所有用户对话"""
        if not self.data_dir.exists():
            return
            
        for file in self.data_dir.glob("*.json"):
            speaker_id = file.stem
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    self.users[speaker_id] = json.load(f)
            except Exception as e:
                logger.warning("加载用户对话失败, file=%s, error=%s", file, str(e))
    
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
            logger.info("创建新用户, speaker_id=%s", speaker_id)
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
    
    def get_history(self, speaker_id: str, include_system: bool = True) -> List[Dict]:
        """
        获取对话历史
        
        Args:
            speaker_id: 说话人ID
            include_system: 是否包含系统提示
            
        Returns:
            消息列表
        """
        user = self.get_or_create_user(speaker_id)
        history = user.get('history', [])
        
        if include_system:
            # 添加系统消息
            return [
                {"role": "system", "content": self.system_prompt}
            ] + history
        return history
    
    def clear_history(self, speaker_id: str):
        """清除对话历史"""
        if speaker_id in self.users:
            self.users[speaker_id]['history'] = []
            self._save_user(speaker_id)
            logger.info("清除对话历史, speaker_id=%s", speaker_id)
    
    def delete_user(self, speaker_id: str) -> bool:
        """删除用户"""
        if speaker_id in self.users:
            del self.users[speaker_id]
            file_path = self.data_dir / f"{speaker_id}.json"
            if file_path.exists():
                file_path.unlink()
            logger.info("删除用户, speaker_id=%s", speaker_id)
            return True
        return False
    
    def list_users(self) -> List[Dict]:
        """列出所有用户"""
        return [
            {
                'speaker_id': sid,
                'name': info.get('name', 'Unknown'),
                'history_count': len(info.get('history', [])),
                'created_at': info.get('created_at', '')
            }
            for sid, info in self.users.items()
        ]


# 便捷函数
def create_dialogue_manager(
    data_dir: str = "data/dialogue",
    **kwargs
) -> DialogueManager:
    """创建对话管理器的便捷函数"""
    return DialogueManager(data_dir=data_dir, **kwargs)