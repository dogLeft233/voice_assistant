"""
Speaker Database Module
说话人数据库

用于注册和识别说话人
"""
import logging
import json
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List

logger = logging.getLogger(__name__)


class SpeakerDatabase:
    """说话人数据库"""
    
    def __init__(self, db_path: str = "data/speakers/speakers.json"):
        """
        初始化说话人数据库
        
        Args:
            db_path: 数据库文件路径
        """
        self.db_path = Path(db_path)
        self.speakers: Dict[str, dict] = {}
        self.encoder = None
        self._load()
        logger.info("SpeakerDatabase 初始化, speaker_count=%s", len(self.speakers))
        
    def _load(self):
        """加载数据库"""
        if self.db_path.exists():
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    self.speakers = json.load(f)
                logger.info("说话人数据库已加载, speaker_count=%s", len(self.speakers))
            except Exception as e:
                logger.error("加载说话人数据库失败, error=%s", str(e))
                self.speakers = {}
                
    def _save(self):
        """保存数据库"""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.speakers, f, indent=2, ensure_ascii=False)
    
    def _get_encoder(self):
        """获取编码器（延迟加载，支持 CAM++ 或 SpeechBrain）"""
        if self.encoder is None:
            try:
                from config.settings import SpeakerConfig
                encoder_type = getattr(SpeakerConfig, 'ENCODER', 'speechbrain').lower()
            except Exception:
                encoder_type = 'speechbrain'
            
            if encoder_type == 'cam++':
                from speaker.cam_encoder import CAMPlusEncoder
                logger.info("使用 CAM++ 编码器")
                self.encoder = CAMPlusEncoder(device="cpu")
            else:
                from speaker.encoder import SpeakerEncoder
                logger.info("使用 SpeechBrain ECAPA-TDNN 编码器")
                self.encoder = SpeakerEncoder()
            
            self.encoder.load_model()
        return self.encoder
    
    def enroll(self, speaker_id: str, name: str, audio_path: str, profile: Optional[dict] = None) -> bool:
        """
        注册新说话人
        
        Args:
            speaker_id: 说话人ID
            name: 说话人名称
            audio_path: 注册用的音频文件路径
            profile: 额外信息
            
        Returns:
            是否成功
        """
        try:
            logger.info("注册新说话人, speaker_id=%s, name=%s", speaker_id, name)
            encoder = self._get_encoder()
            embedding = encoder.encode(audio_path)
            
            self.speakers[speaker_id] = {
                'name': name,
                'embedding': embedding.tolist(),
                'profile': profile or {}
            }
            self._save()
            
            logger.info("说话人注册成功, speaker_id=%s", speaker_id)
            return True
        except Exception as e:
            logger.exception("说话人注册失败, error=%s", str(e))
            return False
    
    def recognize(self, audio_path: str, threshold: float = 0.75) -> Optional[Dict]:
        """
        识别说话人
        
        Args:
            audio_path: 待识别音频
            threshold: 相似度阈值
            
        Returns:
            {'speaker_id': str, 'name': str, 'similarity': float} 或 None
        """
        if not self.speakers:
            logger.warning("说话人数据库为空")
            return None
            
        logger.debug("识别说话人, audio_path=%s", audio_path)
        
        encoder = self._get_encoder()
        embedding = encoder.encode(audio_path)
        
        best_match = None
        best_similarity = threshold
        
        for speaker_id, info in self.speakers.items():
            stored_embedding = np.array(info['embedding'])
            similarity = np.dot(embedding, stored_embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(stored_embedding)
            )
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = {
                    'speaker_id': speaker_id,
                    'name': info['name'],
                    'similarity': float(similarity)
                }
        
        if best_match:
            logger.info("说话人识别成功, speaker_id=%s, similarity=%s", 
                       best_match['speaker_id'], best_match['similarity'])
        else:
            logger.info("说话人识别未匹配, similarity < %s", threshold)
                
        return best_match
    
    def get(self, speaker_id: str) -> Optional[Dict]:
        """获取说话人信息"""
        return self.speakers.get(speaker_id)
    
    def list_speakers(self) -> List[Dict]:
        """列出所有已注册的说话人"""
        return [
            {'speaker_id': k, 'name': v['name'], 'profile': v.get('profile', {})}
            for k, v in self.speakers.items()
        ]
    
    def delete(self, speaker_id: str) -> bool:
        """删除说话人"""
        if speaker_id in self.speakers:
            del self.speakers[speaker_id]
            self._save()
            logger.info("说话人已删除, speaker_id=%s", speaker_id)
            return True
        return False
    
    def is_name_taken(self, name: str, exclude_speaker_id: str = None) -> bool:
        """
        检查名称是否已被使用
        
        Args:
            name: 要检查的名称
            exclude_speaker_id: 排除的用户ID（用于重命名时跳过自己）
            
        Returns:
            是否已被使用
        """
        name_lower = name.lower().strip()
        for speaker_id, info in self.speakers.items():
            if exclude_speaker_id and speaker_id == exclude_speaker_id:
                continue
            if info.get('name', '').lower().strip() == name_lower:
                return True
        return False
    
    def get_next_guest_name(self) -> str:
        """
        获取下一个可用访客名称
        
        Returns:
            访客名称，如"访客1"
        """
        existing_names = {s['name'] for s in self.speakers.values()}
        i = 1
        while f"访客{i}" in existing_names:
            i += 1
        return f"访客{i}"
    
    def generate_speaker_id(self) -> str:
        """
        生成新的说话人ID
        
        Returns:
            说话人ID
        """
        import uuid
        existing_ids = set(self.speakers.keys())
        while True:
            new_id = f"speaker_{uuid.uuid4().hex[:8]}"
            if new_id not in existing_ids:
                return new_id
    
    def rename(self, speaker_id: str, new_name: str) -> tuple[bool, str]:
        """
        重命名说话人（检查重名）
        
        Args:
            speaker_id: 说话人ID
            new_name: 新名称
            
        Returns:
            (是否成功, 消息)
        """
        if speaker_id not in self.speakers:
            return False, "用户不存在"
        
        # 检查重名
        if self.is_name_taken(new_name, exclude_speaker_id=speaker_id):
            return False, f"名称'{new_name}'已被使用，请更换"
        
        old_name = self.speakers[speaker_id]['name']
        self.speakers[speaker_id]['name'] = new_name.strip()
        self._save()
        
        logger.info("用户重命名, speaker_id=%s, old=%s, new=%s", 
                   speaker_id, old_name, new_name)
        return True, f"已将'{old_name}'重命名为'{new_name}'"
    
    def register_with_name(self, name: str, audio_path: str, profile: dict = None) -> tuple[Optional[str], str]:
        """
        直接通过声音注册新用户（不需要预先指定ID）
        自动检查重名，如果重名则注册失败
        
        Args:
            name: 用户名称
            audio_path: 音频文件路径
            profile: 额外信息
            
        Returns:
            (speaker_id 或 None, 消息)
        """
        # 检查重名
        if self.is_name_taken(name):
            return None, f"名称'{name}'已被使用，请使用其他名称"
        
        # 生成ID并注册
        speaker_id = self.generate_speaker_id()
        
        if self.enroll(speaker_id, name, audio_path, profile):
            return speaker_id, f"欢迎新用户'{name}'！"
        else:
            return None, "注册失败，请重试"
    
    def update(self, speaker_id: str, **kwargs) -> bool:
        """更新说话人信息"""
        if speaker_id in self.speakers:
            self.speakers[speaker_id].update(kwargs)
            self._save()
            return True
        return False


def create_speaker_database(db_path: str = "data/speakers/speakers.json") -> SpeakerDatabase:
    """创建说话人数据库的便捷函数"""
    return SpeakerDatabase(db_path=db_path)