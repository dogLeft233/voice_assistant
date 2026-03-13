"""
Dynamic Speaker Embedding System
动态说话人声纹系统：支持声纹特征的动态更新

基于研究最佳实践：
- Duke University (2025): 增量序列对验证 (ISSV)
- Springer (2024): 线性插值更新 (α=0.1)
- Interspeech: 指数移动平均 (EMA)
"""
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    """验证结果"""
    status: str  # 'new_user', 'high_confidence', 'confident_match', 'ambiguous', 'rejected'
    speaker_id: Optional[str]
    similarity: float
    should_update: bool
    message: str
    candidates: List[Dict] = field(default_factory=list)


class DynamicSpeakerEmbedding:
    """动态声纹特征系统"""
    
    def __init__(
        self,
        # 基础参数
        embedding_dim: int = 192,
        
        # 验证阈值
        similarity_threshold: float = 0.85,
        
        # 更新策略 (文献推荐 α=0.1)
        update_alpha: float = 0.1,
        min_samples_to_update: int = 3,
        
        # 置信度控制
        confidence_margin: float = 0.08,  # 最高必须高出第二名 8%
        high_confidence_threshold: float = 0.93,  # >93% 直接更新
        
        # 拒绝模糊匹配
        reject_ambiguous: bool = True,
        
        # 自适应阈值
        enable_adaptive_threshold: bool = True,
    ):
        self.embedding_dim = embedding_dim
        self.threshold = similarity_threshold
        self.update_alpha = update_alpha
        self.min_samples = min_samples_to_update
        self.confidence_margin = confidence_margin
        self.high_confidence = high_confidence_threshold
        self.reject_ambiguous = reject_ambiguous
        self.enable_adaptive = enable_adaptive_threshold
        
        # 待更新的 embedding 队列
        self._pending_embeddings: Dict[str, List[np.ndarray]] = {}
        
        # 验证历史（用于自适应阈值）
        self._verification_history: Dict[str, List[float]] = {}
        
        logger.info("DynamicSpeakerEmbedding 初始化, threshold=%.2f, alpha=%.2f", 
                   similarity_threshold, update_alpha)
    
    def verify_and_update(
        self,
        current_embedding: np.ndarray,
        stored_embeddings: Dict[str, np.ndarray],
    ) -> VerificationResult:
        """
        验证并可能更新声纹特征
        
        Args:
            current_embedding: 当前音频提取的 embedding (192维)
            stored_embeddings: 已注册用户的 embedding 字典 {speaker_id: embedding}
            
        Returns:
            VerificationResult
        """
        # 归一化当前 embedding
        current_emb = current_embedding / np.linalg.norm(current_embedding)
        
        # 1. 找到所有候选匹配
        candidates = self._find_candidates(current_emb, stored_embeddings)
        
        # 2. 处理无候选情况
        if not candidates:
            return VerificationResult(
                status='new_user',
                speaker_id=None,
                similarity=0.0,
                should_update=False,
                message='未找到匹配用户，需要注册新用户'
            )
        
        # 3. 按相似度排序
        candidates.sort(key=lambda x: x['similarity'], reverse=True)
        best = candidates[0]
        second = candidates[1] if len(candidates) > 1 else None
        
        # 4. 计算自适应阈值
        current_threshold = self._get_adaptive_threshold(best['speaker_id']) \
            if self.enable_adaptive else self.threshold
        
        # 5. 决策逻辑
        return self._make_decision(
            best=best,
            second=second,
            current_emb=current_emb,
            candidates=candidates,
            current_threshold=current_threshold
        )
    
    def _find_candidates(
        self,
        current_emb: np.ndarray,
        stored_embeddings: Dict[str, np.ndarray]
    ) -> List[Dict]:
        """找到所有高于阈值的候选"""
        candidates = []
        
        for speaker_id, stored_emb in stored_embeddings.items():
            # 归一化
            if isinstance(stored_emb, list):
                stored_emb = np.array(stored_emb)
            stored_emb = stored_emb / np.linalg.norm(stored_emb)
            
            # 余弦相似度
            similarity = np.dot(current_emb, stored_emb)
            
            if similarity >= self.threshold:
                candidates.append({
                    'speaker_id': speaker_id,
                    'similarity': float(similarity),
                    'embedding': stored_emb
                })
        
        return candidates
    
    def _make_decision(
        self,
        best: Dict,
        second: Optional[Dict],
        current_emb: np.ndarray,
        candidates: List[Dict],
        current_threshold: float
    ) -> VerificationResult:
        """根据各种条件做出验证决策"""
        
        # 情况1: 极高相似度 - 直接通过
        if best['similarity'] >= self.high_confidence:
            self._record_verification(best['speaker_id'], best['similarity'])
            
            return VerificationResult(
                status='high_confidence',
                speaker_id=best['speaker_id'],
                similarity=best['similarity'],
                should_update=True,  # 直接更新
                message=f'高置信度匹配(>{self.high_confidence})，直接更新声纹'
            )
        
        # 情况2: 多候选 - 检查置信度差距
        if second is not None:
            confidence_gap = best['similarity'] - second['similarity']
            
            if confidence_gap < self.confidence_margin:
                # 差距太小，可能是误匹配
                if self.reject_ambiguous:
                    self._record_verification(best['speaker_id'], best['similarity'])
                    return VerificationResult(
                        status='ambiguous',
                        speaker_id=None,
                        similarity=best['similarity'],
                        should_update=False,
                        message=f'匹配模糊 (差距{confidence_gap:.3f}<{self.confidence_margin})，已拒绝',
                        candidates=candidates
                    )
        
        # 情况3: 通过阈值检查，收集样本
        if best['similarity'] >= current_threshold:
            self._record_verification(best['speaker_id'], best['similarity'])
            
            # 收集样本用于后续更新
            self._collect_for_update(best['speaker_id'], current_emb)
            
            # 检查是否满足更新条件
            pending_count = len(self._pending_embeddings.get(best['speaker_id'], []))
            
            if pending_count >= self.min_samples:
                # 执行更新
                return VerificationResult(
                    status='confident_match',
                    speaker_id=best['speaker_id'],
                    similarity=best['similarity'],
                    should_update=True,
                    message=f'验证通过，已累积{pending_count}个样本，将更新声纹'
                )
            else:
                return VerificationResult(
                    status='normal_match',
                    speaker_id=best['speaker_id'],
                    similarity=best['similarity'],
                    should_update=False,
                    message=f'验证通过，还需{self.min_samples - pending_count}个样本后更新'
                )
        
        # 情况4: 不通过阈值
        return VerificationResult(
            status='rejected',
            speaker_id=best['speaker_id'],
            similarity=best['similarity'],
            should_update=False,
            message=f'验证失败 (相似度{best["similarity"]:.3f}<阈值{current_threshold:.3f})'
        )
    
    def _collect_for_update(self, speaker_id: str, embedding: np.ndarray):
        """收集高质量 embedding 样本"""
        if speaker_id not in self._pending_embeddings:
            self._pending_embeddings[speaker_id] = []
        
        self._pending_embeddings[speaker_id].append(embedding)
        
        # 保留最近的样本
        max_pending = self.min_samples * 2
        if len(self._pending_embeddings[speaker_id]) > max_pending:
            self._pending_embeddings[speaker_id] = \
                self._pending_embeddings[speaker_id][-max_pending:]
    
    def should_update(self, speaker_id: str) -> bool:
        """检查是否应该更新指定用户的声纹"""
        samples = self._pending_embeddings.get(speaker_id, [])
        return len(samples) >= self.min_samples
    
    def update_embedding(
        self,
        speaker_id: str,
        current_embedding: np.ndarray
    ) -> Tuple[np.ndarray, int]:
        """
        执行声纹更新 - 使用指数移动平均 (EMA)
        
        Args:
            speaker_id: 用户ID
            current_embedding: 当前的实时 embedding
            
        Returns:
            (更新后的 embedding, 使用的样本数)
        """
        # 获取待更新的样本
        samples = self._pending_embeddings.get(speaker_id, [])
        
        if not samples:
            logger.warning(f"没有待更新样本 speaker_id={speaker_id}")
            # 就使用当前 embedding
            return current_embedding / np.linalg.norm(current_embedding), 0
        
        # 取最近的 N 个样本
        recent_samples = samples[-self.min_samples:]
        
        # 归一化后取平均
        new_avg = np.mean(recent_samples, axis=0)
        new_avg = new_avg / np.linalg.norm(new_avg)
        
        # 从用户存储获取原来的 embedding
        stored_emb = self.get_stored_embedding_for_update(speaker_id)
        
        if stored_emb is not None:
            # EMA 更新: new = α * avg(new) + (1-α) * old
            updated_emb = self.update_alpha * new_avg + (1 - self.update_alpha) * stored_emb
        else:
            # 没有历史就用新的
            updated_emb = new_avg
        
        # 归一化
        updated_emb = updated_emb / np.linalg.norm(updated_emb)
        
        # 清空队列
        self._pending_embeddings[speaker_id] = []
        
        logger.info(f"动态更新声纹: speaker_id={speaker_id}, 样本数={len(recent_samples)}, alpha={self.update_alpha}")
        
        return updated_emb, len(recent_samples)
    
    def get_stored_embedding_for_update(self, speaker_id: str) -> Optional[np.ndarray]:
        """获取存储的 embedding（供子类重写）"""
        # 子类需要实现从实际存储获取
        raise NotImplementedError("需要在子类实现")
    
    def _record_verification(self, speaker_id: str, similarity: float):
        """记录验证结果用于自适应阈值"""
        if speaker_id not in self._verification_history:
            self._verification_history[speaker_id] = []
        
        self._verification_history[speaker_id].append(similarity)
        
        # 保留最近 20 条记录
        if len(self._verification_history[speaker_id]) > 20:
            self._verification_history[speaker_id] = \
                self._verification_history[speaker_id][-20:]
    
    def _get_adaptive_threshold(self, speaker_id: str) -> float:
        """基于验证历史动态调整阈值"""
        history = self._verification_history.get(speaker_id, [])
        
        if not history:
            return self.threshold
        
        recent_scores = history[-10:]
        avg_score = np.mean(recent_scores)
        
        # 动态调整
        if avg_score > 0.92:
            # 历史表现很好，可以提高阈值
            return min(self.threshold + 0.03, 0.95)
        elif avg_score < 0.78:
            # 有过低分记录，降低阈值避免误拒
            return max(self.threshold - 0.05, 0.70)
        
        return self.threshold
    
    def get_pending_count(self, speaker_id: str) -> int:
        """获取待更新样本数量"""
        return len(self._pending_embeddings.get(speaker_id, []))
    
    def clear_pending(self, speaker_id: str):
        """清空待更新队列"""
        if speaker_id in self._pending_embeddings:
            self._pending_embeddings[speaker_id] = []
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            'threshold': self.threshold,
            'update_alpha': self.update_alpha,
            'min_samples': self.min_samples,
            'pending_users': len(self._pending_embeddings),
            'high_confidence': self.high_confidence,
            'confidence_margin': self.confidence_margin,
        }