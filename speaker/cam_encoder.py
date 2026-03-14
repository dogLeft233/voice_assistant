"""
CAM++ Speaker Encoder Module
说话人嵌入编码器 - 基于阿里云 FunASR 的 CAM++ 模型

使用方式:
    from speaker.cam_encoder import CAMPlusEncoder
    
    encoder = CAMPlusEncoder(device="cpu")
    encoder.load_model()
    embedding = encoder.encode("test.wav")
"""
import os
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)


class CAMPlusEncoder:
    """CAM++ 说话人嵌入编码器"""
    
    def __init__(
        self,
        model_name: str = "iic/speech_campplus_sv_zh-cn_16k-common",
        device: Optional[str] = None
    ):
        """
        初始化 CAM++ 编码器
        
        Args:
            model_name: ModelScope 模型名称
            device: 设备 "cpu" 或 "cuda"
        """
        self.model_name = model_name
        self.device = device or ("cuda" if os.getenv("CUDA_AVAILABLE") else "cpu")
        self.model = None
        logger.info("CAM++ Encoder 初始化, model=%s, device=%s", model_name, self.device)
    
    def load_model(self) -> "CAMPlusEncoder":
        """加载 CAM++ 模型"""
        try:
            from funasr import AutoModel
            
            logger.info("正在加载 CAM++ 模型: %s", self.model_name)
            self.model = AutoModel(
                model=self.model_name,
                device=self.device,
                disable_update=True  # 跳过版本检查
            )
            logger.info("✅ CAM++ 模型加载成功")
            return self
        except Exception as e:
            logger.error("CAM++ 模型加载失败: %s", e)
            raise
    
    def encode(self, audio_path: str) -> np.ndarray:
        """
        提取音频的说话人 embedding
        
        Args:
            audio_path: 音频文件路径 (.wav, .mp3 等)
            
        Returns:
            embedding: 192维说话人嵌入向量 (numpy array)
        """
        if self.model is None:
            self.load_model()
        
        # 验证文件存在
        abs_path = os.path.abspath(audio_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"音频文件不存在: {abs_path}")
        
        logger.debug("正在提取 CAM++ embedding: %s", abs_path)
        
        try:
            # 使用 FunASR 生成 embedding
            result = self.model.generate(input=abs_path)
            
            if isinstance(result, list) and len(result) > 0:
                item = result[0]
                if 'spk_embedding' in item:
                    embedding_tensor = item['spk_embedding']
                    
                    # 转换为 numpy 数组
                    if hasattr(embedding_tensor, 'numpy'):
                        embedding = embedding_tensor.detach().cpu().numpy()
                    else:
                        embedding = np.array(embedding_tensor)
                    
                    # 确保是 1D 向量
                    embedding = embedding.flatten()
                    
                    logger.debug("CAM++ embedding 提取成功, shape=%s", embedding.shape)
                    return embedding
                else:
                    raise ValueError(f"结果中无 spk_embedding, keys: {item.keys()}")
            else:
                raise ValueError(f"无效的生成结果: {result}")
                
        except Exception as e:
            logger.error("CAM++ embedding 提取失败: %s", e)
            raise
    
    @property
    def is_loaded(self) -> bool:
        """检查模型是否已加载"""
        return self.model is not None


def create_cam_encoder(device: Optional[str] = None) -> CAMPlusEncoder:
    """创建 CAM++ 编码器的便捷函数"""
    return CAMPlusEncoder(device=device)


# ============ 测试代码 ============
if __name__ == "__main__":
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    
    # 查找测试音频
    test_file = "data/audio/test.wav"
    if len(sys.argv) > 1:
        test_file = sys.argv[1]
    
    if not os.path.exists(test_file):
        # 查找其他音频文件
        for root, dirs, files in os.walk("data"):
            for f in files:
                if f.endswith('.wav'):
                    test_file = os.path.join(root, f)
                    break
    
    print(f"\n{'='*50}")
    print("CAM++ Encoder 测试")
    print(f"{'='*50}")
    print(f"测试音频: {test_file}")
    
    # 创建编码器
    encoder = CAMPlusEncoder(device="cpu")
    
    # 加载模型
    print("\n加载模型...")
    encoder.load_model()
    
    # 提取 embedding
    print("提取 embedding...")
    embedding = encoder.encode(test_file)
    
    print(f"\n✅ 成功!")
    print(f"  Embedding 维度: {embedding.shape}")
    print(f"  前5个值: {embedding[:5]}")
    print(f"  L2范数: {np.linalg.norm(embedding):.4f}")