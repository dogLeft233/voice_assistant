"""
统一用户管理器
整合说话人识别与大模型用户系统
"""
import os
import json
import uuid
import logging
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime

logger = logging.getLogger(__name__)


class UnifiedUserManager:
    """
    统一用户管理器
    
    整合功能：
    - 说话人识别（声纹注册与匹配）
    - 用户画像管理（名字、角色、记忆）
    - 对话历史管理
    """
    
    def __init__(
        self,
        data_dir: str = "data",
        embedding_threshold: float = 0.75
    ):
        """
        初始化统一用户管理器
        
        Args:
            data_dir: 数据目录
            embedding_threshold: 声纹匹配阈值
        """
        self.data_dir = Path(data_dir)
        self.users_dir = self.data_dir / "users"
        self.embedding_threshold = embedding_threshold
        
        # 初始化说话人编码器
        self.speaker_encoder = None
        
        # 内存缓存：speaker_id -> user_data
        self._users_cache: Dict[str, dict] = {}
        self._current_user: Optional[str] = None
        
        # 创建目录
        self.users_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载现有用户
        self._load_all_users()
        
        logger.info("UnifiedUserManager 初始化完成, user_count=%s", len(self._users_cache))
    
    def _get_encoder(self):
        """延迟加载说话人编码器"""
        if self.speaker_encoder is None:
            from speaker.encoder import SpeakerEncoder
            self.speaker_encoder = SpeakerEncoder()
            self.speaker_encoder.load_model()
        return self.speaker_encoder
    
    def _load_all_users(self):
        """加载所有用户数据"""
        for f in self.users_dir.glob("*.json"):
            try:
                with open(f, 'r', encoding='utf-8') as fp:
                    data = json.load(fp)
                self._users_cache[data['speaker_id']] = data
            except Exception as e:
                logger.warning("加载用户失败: %s, error=%s", f.name, e)
    
    def _save_user(self, user_data: dict):
        """保存用户数据"""
        speaker_id = user_data['speaker_id']
        filepath = self.users_dir / f"{speaker_id}.json"
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(user_data, f, indent=2, ensure_ascii=False)
        self._users_cache[speaker_id] = user_data
    
    def _get_user_path(self, speaker_id: str) -> Path:
        """获取用户数据文件路径"""
        return self.users_dir / f"{speaker_id}.json"
    
    # ==================== 说话人识别 ====================
    
    def recognize_or_enroll(self, audio_path: str) -> Dict:
        """
        识别或注册说话人
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            {
                'speaker_id': str,
                'is_new': bool,
                'name': str,
                'similarity': float (如果是老用户)
            }
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 获取声纹
        encoder = self._get_encoder()
        embedding = encoder.encode(audio_path)
        
        # 在已有用户中搜索
        best_match = None
        best_similarity = self.embedding_threshold
        
        for speaker_id, user_data in self._users_cache.items():
            stored_emb = user_data.get('embedding')
            if stored_emb is None:
                continue
            
            # 余弦相似度
            import numpy as np
            stored_emb = np.array(stored_emb)
            similarity = np.dot(embedding, stored_emb) / (
                np.linalg.norm(embedding) * np.linalg.norm(stored_emb)
            )
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = {
                    'speaker_id': speaker_id,
                    'name': user_data.get('name', '未知'),
                    'similarity': float(similarity)
                }
        
        if best_match:
            logger.info("识别到已有用户: %s, similarity=%.4f", 
                       best_match['speaker_id'], best_match['similarity'])
            return {
                'speaker_id': best_match['speaker_id'],
                'is_new': False,
                'name': best_match['name'],
                'similarity': best_match['similarity']
            }
        else:
            # 新用户 - 创建记录
            speaker_id = f"user_{uuid.uuid4().hex[:8]}"
            user_data = {
                'speaker_id': speaker_id,
                'name': f'User_{speaker_id[-6:]}',
                'embedding': embedding.tolist(),
                'role': 'friend',
                'memory': [],
                'created_at': datetime.now().isoformat(),
                'dialogue_history': []
            }
            self._save_user(user_data)
            
            logger.info("创建新用户: %s", speaker_id)
            return {
                'speaker_id': speaker_id,
                'is_new': True,
                'name': user_data['name'],
                'similarity': 0.0
            }
    
    def enroll_existing_user(self, speaker_id: str, audio_path: str):
        """为已有用户注册声纹"""
        if speaker_id not in self._users_cache:
            raise ValueError(f"用户不存在: {speaker_id}")
        
        encoder = self._get_encoder()
        embedding = encoder.encode(audio_path)
        
        user_data = self._users_cache[speaker_id]
        user_data['embedding'] = embedding.tolist()
        self._save_user(user_data)
        
        logger.info("用户 %s 声纹已注册", speaker_id)
    
    # ==================== 用户管理 ====================
    
    def get_user(self, speaker_id: str) -> Optional[Dict]:
        """获取用户数据"""
        return self._users_cache.get(speaker_id)
    
    def update_name(self, speaker_id: str, name: str):
        """更新用户名"""
        if speaker_id not in self._users_cache:
            raise ValueError(f"用户不存在: {speaker_id}")
        
        user_data = self._users_cache[speaker_id]
        old_name = user_data.get('name', '未知')
        user_data['name'] = name
        self._save_user(user_data)
        
        logger.info("用户重命名: %s -> %s", old_name, name)
    
    def update_memory(self, speaker_id: str, memory: List[str]):
        """更新用户记忆"""
        if speaker_id not in self._users_cache:
            raise ValueError(f"用户不存在: {speaker_id}")
        
        user_data = self._users_cache[speaker_id]
        user_data['memory'] = memory
        self._save_user(user_data)
    
    def add_memory(self, speaker_id: str, item: str):
        """添加用户记忆"""
        if speaker_id not in self._users_cache:
            raise ValueError(f"用户不存在: {speaker_id}")
        
        user_data = self._users_cache[speaker_id]
        if 'memory' not in user_data:
            user_data['memory'] = []
        user_data['memory'].append(item)
        self._save_user(user_data)
    
    # ==================== 对话历史 ====================
    
    def add_dialogue(self, speaker_id: str, role: str, content: str):
        """添加对话记录"""
        if speaker_id not in self._users_cache:
            raise ValueError(f"用户不存在: {speaker_id}")
        
        user_data = self._users_cache[speaker_id]
        if 'dialogue_history' not in user_data:
            user_data['dialogue_history'] = []
        
        user_data['dialogue_history'].append({
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat()
        })
        
        # 保留最近50条
        if len(user_data['dialogue_history']) > 50:
            user_data['dialogue_history'] = user_data['dialogue_history'][-50:]
        
        self._save_user(user_data)
    
    def get_dialogue_history(self, speaker_id: str) -> List[Dict]:
        """获取对话历史"""
        user_data = self._users_cache.get(speaker_id, {})
        return user_data.get('dialogue_history', [])
    
    def get_recent_dialogue(self, speaker_id: str, count: int = 10) -> List[Dict]:
        """获取最近N条对话"""
        history = self.get_dialogue_history(speaker_id)
        return history[-count:]
    
    def clear_dialogue(self, speaker_id: str):
        """清空对话历史"""
        if speaker_id not in self._users_cache:
            raise ValueError(f"用户不存在: {speaker_id}")
        
        user_data = self._users_cache[speaker_id]
        user_data['dialogue_history'] = []
        self._save_user(user_data)
    
    # ==================== 用户列表 ====================
    
    def list_users(self) -> List[Dict]:
        """列出所有用户"""
        return [
            {
                'speaker_id': sid,
                'name': data.get('name', '未知'),
                'role': data.get('role', 'friend'),
                'memory_count': len(data.get('memory', [])),
                'has_embedding': 'embedding' in data and data['embedding'] is not None,
                'created_at': data.get('created_at', '')
            }
            for sid, data in self._users_cache.items()
        ]
    
    def delete_user(self, speaker_id: str):
        """删除用户"""
        if speaker_id not in self._users_cache:
            raise ValueError(f"用户不存在: {speaker_id}")
        
        # 删除文件
        filepath = self._get_user_path(speaker_id)
        if filepath.exists():
            filepath.unlink()
        
        # 删除缓存
        del self._users_cache[speaker_id]
        
        logger.info("用户已删除: %s", speaker_id)
    
    # ==================== 当前用户 ====================
    
    def set_current_user(self, speaker_id: str):
        """设置当前用户"""
        if speaker_id not in self._users_cache:
            raise ValueError(f"用户不存在: {speaker_id}")
        self._current_user = speaker_id
        logger.info("切换当前用户: %s", speaker_id)
    
    def get_current_user(self) -> Optional[str]:
        """获取当前用户ID"""
        return self._current_user
    
    def get_current_user_data(self) -> Optional[Dict]:
        """获取当前用户数据"""
        if self._current_user:
            return self._users_cache.get(self._current_user)
        return None


def create_unified_user_manager(data_dir: str = "data") -> UnifiedUserManager:
    """创建统一用户管理器"""
    return UnifiedUserManager(data_dir=data_dir)


# 便捷函数：创建用户（带声纹）
def create_user_with_voice(name: str, audio_path: str, data_dir: str = "data") -> str:
    """
    通过音频创建用户（用于注册场景）
    
    Args:
        name: 用户名称
        audio_path: 音频文件路径
        data_dir: 数据目录
        
    Returns:
        speaker_id
    """
    manager = create_unified_user_manager(data_dir)
    
    # 先尝试识别
    result = manager.recognize_or_enroll(audio_path)
    
    if result['is_new']:
        # 新用户，直接设置名字
        manager.update_name(result['speaker_id'], name)
    else:
        # 老用户，更新名字（可选）
        # manager.update_name(result['speaker_id'], name)
        pass
    
    return result['speaker_id']