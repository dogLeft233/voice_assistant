"""
统一用户管理器
整合说话人识别与大模型用户系统

支持动态声纹更新功能（基于研究最佳实践）：
- 指数移动平均 (EMA) 更新
- 置信度检查（避免误匹配）
- 自适应阈值调整
"""
import os
import json
import uuid
import logging
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime
import numpy as np

logger = logging.getLogger(__name__)

# 尝试导入动态声纹系统
try:
    from speaker.dynamic_embedding import DynamicSpeakerEmbedding
    DYNAMIC_EMBEDDING_AVAILABLE = True
except ImportError:
    DYNAMIC_EMBEDDING_AVAILABLE = False
    logger.warning("动态声纹模块不可用")


class UnifiedUserManager:
    """
    统一用户管理器
    
    整合功能：
    - 说话人识别（声纹注册与匹配）
    - 用户画像管理（名字、角色、记忆）
    - 对话历史管理
    - 动态声纹更新（可选）
    """
    
    class _DynamicUserEmbedding:
        """动态声纹系统的内部实现"""
        
        def __init__(
            self,
            update_alpha: float = 0.1,
            min_samples: int = 3,
            confidence_margin: float = 0.08,
            high_confidence_threshold: float = 0.93,
            threshold: float = 0.85,
        ):
            self.update_alpha = update_alpha
            self.min_samples = min_samples
            self.confidence_margin = confidence_margin
            self.high_confidence = high_confidence_threshold
            self.threshold = threshold
            
            # 待更新的 embedding 队列
            self._pending_embeddings: dict = {}
            # 验证历史
            self._verification_history: dict = {}
        
        def get_pending_count(self, speaker_id: str) -> int:
            """获取待更新样本数量"""
            return len(self._pending_embeddings.get(speaker_id, []))
        
        def verify_and_update(self, current_embedding, stored_embeddings) -> Dict:
            """验证并可能更新"""
            # 归一化
            curr_emb = current_embedding / np.linalg.norm(current_embedding)
            
            # 找候选
            candidates = []
            for speaker_id, stored_emb in stored_embeddings.items():
                stored_emb = np.array(stored_emb)
                stored_emb = stored_emb / np.linalg.norm(stored_emb)
                sim = np.dot(curr_emb, stored_emb)
                if sim >= self.threshold:
                    candidates.append({
                        'speaker_id': speaker_id,
                        'similarity': float(sim),
                        'embedding': stored_emb
                    })
            
            if not candidates:
                return type('Result', (), {
                    'status': 'new_user',
                    'speaker_id': None,
                    'similarity': 0.0,
                    'should_update': False,
                    'message': '无匹配用户'
                })()
            
            # 排序
            candidates.sort(key=lambda x: x['similarity'], reverse=True)
            best = candidates[0]
            second = candidates[1] if len(candidates) > 1 else None
            
            # 高置信度直接更新
            if best['similarity'] >= self.high_confidence:
                return type('Result', (), {
                    'status': 'high_confidence',
                    'speaker_id': best['speaker_id'],
                    'similarity': best['similarity'],
                    'should_update': True,
                    'message': '高置信度匹配'
                })()
            
            # 检查置信度差距
            if second:
                gap = best['similarity'] - second['similarity']
                if gap < self.confidence_margin:
                    return type('Result', (), {
                        'status': 'ambiguous',
                        'speaker_id': best['speaker_id'],
                        'similarity': best['similarity'],
                        'should_update': False,
                        'message': f'差距{gap:.3f}过小',
                        'candidates': candidates
                    })()
            
            # 收集样本
            self._collect_for_update(best['speaker_id'], curr_emb)
            pending = len(self._pending_embeddings.get(best['speaker_id'], []))
            
            should_update = pending >= self.min_samples
            
            return type('Result', (), {
                'status': 'confident_match' if should_update else 'normal_match',
                'speaker_id': best['speaker_id'],
                'similarity': best['similarity'],
                'should_update': should_update,
                'message': f'还差{self.min_samples - pending}个样本' if not should_update else '可更新'
            })()
        
        def _collect_for_update(self, speaker_id: str, embedding: np.ndarray):
            if speaker_id not in self._pending_embeddings:
                self._pending_embeddings[speaker_id] = []
            self._pending_embeddings[speaker_id].append(embedding)
            max_pending = self.min_samples * 2
            if len(self._pending_embeddings[speaker_id]) > max_pending:
                self._pending_embeddings[speaker_id] = self._pending_embeddings[speaker_id][-max_pending:]
        
        def should_update(self, speaker_id: str) -> bool:
            samples = self._pending_embeddings.get(speaker_id, [])
            return len(samples) >= self.min_samples
        
        def update_embedding(self, speaker_id: str, current_embedding) -> tuple:
            samples = self._pending_embeddings.get(speaker_id, [])
            if not samples:
                return current_embedding / np.linalg.norm(current_embedding), 0
            
            recent = samples[-self.min_samples:]
            new_avg = np.mean(recent, axis=0)
            new_avg = new_avg / np.linalg.norm(new_avg)
            
            # 简单更新：使用平均（不保留历史）
            updated = new_avg
            
            self._pending_embeddings[speaker_id] = []
            return updated, len(recent)
    
    def __init__(
        self,
        data_dir: str = "data",
        embedding_threshold: float = 0.25,  # 研究推荐值
        # 动态声纹更新参数
        enable_dynamic_update: bool = True,
        dynamic_update_alpha: float = 0.1,
        dynamic_min_samples: int = 2,  # 减少到2次
        dynamic_confidence_margin: float = 0.05,  # 降低差距要求
        dynamic_high_confidence: float = 0.50,  # 降低高置信度阈值
    ):
        """
        初始化统一用户管理器
        
        Args:
            data_dir: 数据目录
            embedding_threshold: 声纹匹配阈值
            enable_dynamic_update: 启用动态声纹更新
            dynamic_update_alpha: EMA更新权重 (推荐0.1)
            dynamic_min_samples: 累积多少样本后更新
            dynamic_confidence_margin: 置信度差距阈值
            dynamic_high_confidence: 高置信度阈值
        """
        self.data_dir = Path(data_dir)
        self.users_dir = self.data_dir / "users"
        self.embedding_threshold = embedding_threshold
        
        # 动态声纹更新配置
        self.enable_dynamic_update = enable_dynamic_update
        self.dynamic_update_alpha = dynamic_update_alpha
        self.dynamic_min_samples = dynamic_min_samples
        
        # 初始化说话人编码器
        self.speaker_encoder = None
        
        # 内存缓存：speaker_id -> user_data
        self._users_cache: Dict[str, dict] = {}
        self._current_user: Optional[str] = None
        
        # 动态声纹系统
        self._dynamic_system = None
        if enable_dynamic_update and DYNAMIC_EMBEDDING_AVAILABLE:
            self._dynamic_system = self._DynamicUserEmbedding(
                update_alpha=dynamic_update_alpha,
                min_samples=dynamic_min_samples,
                confidence_margin=dynamic_confidence_margin,
                high_confidence_threshold=dynamic_high_confidence,
                threshold=embedding_threshold,
            )
        
        # 创建目录
        self.users_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载现有用户
        self._load_all_users()
        
        logger.info("UnifiedUserManager 初始化完成, user_count=%s, dynamic_update=%s", 
                   len(self._users_cache), enable_dynamic_update)
    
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
        识别或注册说话人（支持动态声纹更新）
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            {
                'speaker_id': str,
                'is_new': bool,
                'name': str,
                'similarity': float,
                'embedding_updated': bool (是否更新了声纹)
            }
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 获取声纹
        encoder = self._get_encoder()
        embedding = encoder.encode(audio_path)
        
        # 构建存储的 embeddings 字典
        stored_embeddings = {}
        for speaker_id, user_data in self._users_cache.items():
            stored_emb = user_data.get('embedding')
            if stored_emb is not None:
                stored_embeddings[speaker_id] = np.array(stored_emb)
        
        # 📊 计算与所有已注册用户的相似度
        if stored_embeddings:
            logger.info("🔍 声纹识别: 已有 %d 个注册用户", len(stored_embeddings))
            emb_norm = embedding / np.linalg.norm(embedding)
            for sid, stored_emb in stored_embeddings.items():
                stored_norm = stored_emb / np.linalg.norm(stored_emb)
                sim = float(np.dot(emb_norm, stored_norm))
                name = self._users_cache.get(sid, {}).get('name', '未知')
                logger.info("   📊 与 %s (%s) 相似度: %.4f", sid, name, sim)
        
        # 使用动态声纹系统
        if self._dynamic_system and stored_embeddings:
            result = self._dynamic_system.verify_and_update(
                current_embedding=embedding,
                stored_embeddings=stored_embeddings
            )
            
            # 📊 记录动态系统决策
            logger.info("🎯 动态声纹决策: status=%s, similarity=%.4f, should_update=%s, message=%s",
                       result.status, result.similarity, result.should_update, result.message)
            
            if result.status in ('high_confidence', 'confident_match'):
                pending = self._dynamic_system.get_pending_count(result.speaker_id)
                logger.info("   📈 待更新样本数: %d", pending)
            
            # 处理验证结果
            if result.status == 'new_user':
                # 没有匹配，需要创建新用户
                return self._create_new_user(embedding)
            
            elif result.status in ('high_confidence', 'confident_match', 'normal_match'):
                # 找到匹配的用户
                speaker_id = result.speaker_id
                user_data = self._users_cache.get(speaker_id, {})
                
                # 检查是否需要更新声纹
                embedding_updated = False
                if result.should_update and self._dynamic_system.should_update(speaker_id):
                    updated_emb, sample_count = self._dynamic_system.update_embedding(
                        speaker_id, embedding
                    )
                    # 保存更新后的声纹
                    user_data['embedding'] = updated_emb.tolist()
                    self._save_user(user_data)
                    embedding_updated = True
                    logger.info("🔄 动态更新声纹: speaker_id=%s, 样本数=%d, new_embedding[0:5]=%s", 
                               speaker_id, sample_count, updated_emb[:5].tolist())
                
                return {
                    'speaker_id': speaker_id,
                    'is_new': False,
                    'name': user_data.get('name', '未知'),
                    'similarity': result.similarity,
                    'embedding_updated': embedding_updated,
                    'update_message': result.message if embedding_updated else None
                }
            
            elif result.status == 'ambiguous':
                # 多个候选者相似度接近
                logger.warning("匹配模糊: %s", result.message)
                # 仍然返回最佳匹配，但不更新
                speaker_id = result.candidates[0]['speaker_id']
                user_data = self._users_cache.get(speaker_id, {})
                return {
                    'speaker_id': speaker_id,
                    'is_new': False,
                    'name': user_data.get('name', '未知'),
                    'similarity': result.similarity,
                    'embedding_updated': False,
                    'warning': result.message
                }
            
            else:  # rejected
                # 验证失败 - 按新用户处理或返回错误
                logger.warning("验证失败: %s", result.message)
                # 这里我们选择继续作为新用户处理，保持兼容性
                return self._create_new_user(embedding)
        
        # 回退到原始逻辑（禁用动态更新或无存储用户）
        return self._recognize_or_enroll_fallback(embedding)
    
    def _recognize_or_enroll_fallback(self, embedding: np.ndarray) -> Dict:
        """原始的识别/注册逻辑（无动态更新）"""
        # 在已有用户中搜索
        best_match = None
        best_similarity = self.embedding_threshold
        
        for speaker_id, user_data in self._users_cache.items():
            stored_emb = user_data.get('embedding')
            if stored_emb is None:
                continue
            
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
            logger.info("👤 识别到已有用户: %s (%s), similarity=%.4f, is_new=%s",
                       best_match['speaker_id'], best_match['name'], best_match['similarity'], False)
            return {
                'speaker_id': best_match['speaker_id'],
                'is_new': False,
                'name': best_match['name'],
                'similarity': best_match['similarity'],
                'embedding_updated': False
            }
        else:
            return self._create_new_user(embedding)
    
    def _create_new_user(self, embedding: np.ndarray) -> Dict:
        """创建新用户"""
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
        
        logger.info("🆕 创建新用户: %s (当前共有 %d 个用户)", speaker_id, len(self._users_cache))
        return {
            'speaker_id': speaker_id,
            'is_new': True,
            'name': user_data['name'],
            'similarity': 0.0,
            'embedding_updated': False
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