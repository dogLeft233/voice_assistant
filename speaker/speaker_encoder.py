import os
import logging
import torch
import numpy as np
import json
import huggingface_hub
from pathlib import Path
from typing import Optional, Dict, List
from huggingface_hub import snapshot_download

# ==========================================
# 魔法补丁：必须保留，防止加载本地 YAML 时内部触发下载器报错
_original_download = huggingface_hub.hf_hub_download
def _patched_download(*args, **kwargs):
    kwargs.pop('use_auth_token', None)
    return _original_download(*args, **kwargs)
huggingface_hub.hf_hub_download = _patched_download
# ==========================================

# ==========================================
# 动态兼容性导入：适配 SpeechBrain 1.0.3+
# ==========================================
try:
    # 尝试 1.0.3 常用的扁平化路径
    from speechbrain.inference import EncoderClassifier
except ImportError:
    try:
        # 尝试 1.0.x 的子模块路径
        from speechbrain.inference.speakers import EncoderClassifier
    except ImportError:
        # 兼容旧版本
        from speechbrain.pretrained import EncoderClassifier

logger = logging.getLogger(__name__)

class SpeakerEncoder:
    """说话人嵌入编码器"""
    
    def __init__(
        self,
        model_source: str = "speechbrain/spkrec-ecapa-voxceleb",
        device: Optional[str] = None
    ):
        self.model_source = model_source
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        
    def load_model(self) -> "SpeakerEncoder":
        # 定位项目根目录下的 assets/models/speaker_ecapa
        base_dir = Path(__file__).resolve().parent.parent
        local_dir = base_dir / "assets" / "models" / "speaker_ecapa"
        local_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"正在准备模型，目标路径: {local_dir}")
        
        try:
            # 1. 下载仓库（1.0.3 强烈推荐这种离线化处理方式）
            model_path = snapshot_download(
                repo_id=self.model_source,
                local_dir=str(local_dir),
                local_dir_use_symlinks=False,
                allow_patterns=["*.yaml", "*.ckpt", "*.txt"]
            )
            
            # 2. 加载模型（使用上面 try/except 导入的类）
            # 注意：source 传入本地文件夹路径会跳过所有在线 404 检查
            self.model = EncoderClassifier.from_hparams(
                source=model_path,
                savedir=model_path,
                run_opts={"device": self.device}
            )
            logger.info("✅ 说话人识别模型加载成功！")
            
        except Exception as e:
            logger.error(f"❌ 模型就绪失败: {e}")
            raise
        return self
    
    def encode(self, audio_path: str) -> np.ndarray:
        """
        提取音频的说话人 embedding
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
             embedding 向量
        """
        if self.model is None:
            self.load_model()
            
        logger.debug("正在提取说话人 embedding, audio_path=%s", audio_path)
        
        # SpeechBrain 1.0 新 API
        embedding = self.model.encode_file(audio_path)
        
        # 确保返回 numpy 数组
        if hasattr(embedding, 'numpy'):
            embedding = embedding.numpy()
        
        # 展平并返回
        embedding = embedding.flatten()
        logger.debug("说话人 embedding 提取完成, shape=%s", str(embedding.shape))
        
        return embedding
    
    def encode_batch(self, audio_paths: List[str]) -> np.ndarray:
        """
        批量提取 embedding
        
        Args:
            audio_paths: 音频文件路径列表
            
        Returns:
            (n, embedding_dim) embedding 矩阵
        """
        if self.model is None:
            self.load_model()
            
        logger.info("批量提取说话人 embedding, count=%s", len(audio_paths))
        
        embeddings = self.model.encode_batch(audio_paths)
        
        if hasattr(embeddings, 'numpy'):
            embeddings = embeddings.numpy()
            
        return embeddings
    
    @property
    def is_loaded(self) -> bool:
        return self.model is not None


class SpeakerDatabase:
    """说话人数据库"""
    
    def __init__(self, db_path: str = "data/speakers/speakers.json"):
        self.db_path = Path(db_path)
        self.speakers: Dict[str, dict] = {}
        self.encoder = SpeakerEncoder()
        self._load()
        
    def _load(self):
        """加载数据库"""
        if self.db_path.exists():
            with open(self.db_path, 'r', encoding='utf-8') as f:
                self.speakers = json.load(f)
        logger.info("说话人数据库已加载, speaker_count=%s", len(self.speakers))
                
    def _save(self):
        """保存数据库"""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.speakers, f, indent=2, ensure_ascii=False)
    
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
            embedding = self.encoder.encode(audio_path)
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
            
        logger.info("识别说话人, audio_path=%s", audio_path)
        
        embedding = self.encoder.encode(audio_path)
        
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


# 便捷函数
def create_speaker_encoder(device: Optional[str] = None) -> SpeakerEncoder:
    return SpeakerEncoder(device=device)


if __name__ == '__main__':
    # 测试
    encoder = SpeakerEncoder()
    logger.info("Speaker encoder initialized, device=%s", encoder.device)
    print("Ready to encode speaker embeddings")