"""
Speaker Encoder Module
说话人嵌入编码器

基于 SpeechBrain ECAPA-TDNN 实现
"""
import logging
import torch
import numpy as np
from speechbrain.inference import EncoderClassifier
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class SpeakerEncoder:
    """说话人嵌入编码器"""
    
    def __init__(
        self,
        model_source: str = "speechbrain/spkrec-ecapa-voxceleb",
        device: Optional[str] = None
    ):
        """
        初始化说话人编码器
        
        Args:
            model_source: SpeechBrain 模型源
            device: 设备 'cuda' 或 'cpu'
        """
        self.model_source = model_source
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        logger.info("SpeakerEncoder 初始化, model=%s, device=%s", model_source, self.device)
        
    def load_model(self) -> "SpeakerEncoder":
        """加载预训练模型"""
        logger.info("正在加载说话人识别模型, model=%s, device=%s", self.model_source, self.device)
        try:
            self.model = EncoderClassifier.from_hparams(
                source=self.model_source,
                savedir="~/.cache/speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": self.device}
            )
            logger.info("说话人识别模型加载成功, model=%s", self.model_source)
        except Exception as e:
            logger.error("说话人识别模型加载失败, error=%s", str(e))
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
    
    def encode_batch(self, audio_paths: list) -> np.ndarray:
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
        """检查模型是否已加载"""
        return self.model is not None


def create_speaker_encoder(device: Optional[str] = None) -> SpeakerEncoder:
    """创建说话人编码器的便捷函数"""
    return SpeakerEncoder(device=device)