"""
Speaker Encoder Module
说话人嵌入编码器

基于 SpeechBrain ECAPA-TDNN 实现
"""
import logging
import torch
import numpy as np
import os
import huggingface_hub  # 必须先导入这个
from pathlib import Path
from typing import Optional
from huggingface_hub import snapshot_download

# ==========================================
# 核心修复：魔法补丁
# 拦截 hf_hub_download 函数，强行吃掉已废弃的 'use_auth_token' 参数
# ==========================================
_original_download = huggingface_hub.hf_hub_download
def _patched_download(*args, **kwargs):
    kwargs.pop('use_auth_token', None)  # 如果有这个参数，直接丢弃
    return _original_download(*args, **kwargs)
huggingface_hub.hf_hub_download = _patched_download
# ==========================================

# 补丁之后再导入 speechbrain
from speechbrain.inference import EncoderClassifier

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
        logger.info("SpeakerEncoder 初始化, model=%s, device=%s", model_source, self.device)
        
    def load_model(self) -> "SpeakerEncoder":
        """加载预训练模型（包含自动化本地存储逻辑）"""
        # 1. 动态定位 assets/models/speaker_ecapa
        # 假设当前文件在 speaker/ 目录下，向上跳一级到根目录
        base_dir = Path(__file__).resolve().parent.parent
        local_dir = base_dir / "assets" / "models" / "speaker_ecapa"
        local_dir.mkdir(parents=True, exist_ok=True)

        logger.info("正在准备说话人识别模型, 目标路径: %s", local_dir)
        
        try:
            # 2. 预先下载模型仓库，避开 speechbrain 内部直接探测 404 的问题
            model_path = snapshot_download(
                repo_id=self.model_source,
                local_dir=str(local_dir),
                local_dir_use_symlinks=False,
                allow_patterns=["*.yaml", "*.ckpt", "*.txt"]
            )

            # 3. 使用本地路径加载
            self.model = EncoderClassifier.from_hparams(
                source=model_path,
                savedir=model_path,
                run_opts={"device": self.device}
            )
            logger.info("说话人识别模型加载成功, model=%s", self.model_source)
        except Exception as e:
            logger.error("说话人识别模型加载失败, error=%s", str(e))
            raise
        return self
    
    def encode(self, audio_path: str, preprocess: bool = False) -> np.ndarray:
        """
        提取音频的说话人 embedding
        
        Args:
            audio_path: 音频文件路径
            preprocess: 是否进行音频预处理（统一为3秒）
        """
        if self.model is None:
            self.load_model()
            
        # 1. 强制使用绝对路径，解决 WSL 相对路径问题
        abs_path = os.path.abspath(audio_path)
        if not os.path.exists(abs_path):
             raise FileNotFoundError(f"Python 确认找不到文件: {abs_path}")

        logger.debug("正在提取说话人 embedding, audio_path=%s", abs_path)
        
        # 2. 音频预处理（统一为3秒，提高识别准确率）
        if preprocess:
            try:
                from audio.preprocessor import AudioPreprocessor
                processor = AudioPreprocessor(target_duration=3.0)
                samples, sr = processor.process(abs_path)
                # 保存预处理后的音频到临时文件
                import tempfile
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                    tmp_path = tmp.name
                # 用 pydub 保存
                from pydub import AudioSegment
                samples_int = (samples * 32767).astype(np.int16)
                audio = AudioSegment(
                    samples_int.tobytes(),
                    frame_rate=sr,
                    sample_width=2,
                    channels=1
                )
                audio.export(tmp_path, format='wav')
                abs_path = tmp_path
                logger.info("音频预处理完成: 时长 %.2fs", len(samples)/sr)
            except Exception as e:
                logger.warning("音频预处理失败: %s，使用原始音频", e)
        
        try:
            # 方案 A: 尝试通过 torchaudio 手动加载，增加对 backend 的容错
            import torchaudio
            # 强制尝试使用 soundfile 后端（它通常比 sox 在 WSL 下更稳）
            try:
                signal, fs = torchaudio.load(abs_path)
            except:
                # 方案 B: 如果 torchaudio 挂了，用更原始的 soundfile 库
                import soundfile as sf
                data, fs = sf.read(abs_path)
                signal = torch.from_numpy(data).float()
                if len(signal.shape) == 1:
                    signal = signal.unsqueeze(0) # 变为 [1, T] 
                else:
                    signal = signal.T # 确保是 [Channels, Time]
            
            # 方案 C: SpeechBrain 模型通常需要单声道 (Mono)
            if signal.shape[0] > 1:
                signal = torch.mean(signal, dim=0, keepdim=True)

            # 方案 D: 采样率对齐 (ECAPA 需要 16000Hz)
            if fs != 16000:
                import torchaudio.transforms as T
                resampler = T.Resample(fs, 16000)
                signal = resampler(signal)
            
            # 2. 推理：此时 signal 的维度应该是 [1, T]
            # 我们直接把 Tensor 交给 encode_batch
            embedding = self.model.encode_batch(signal.to(self.device))
            
        except Exception as e:
            logger.error(f"音频加载或处理失败: {e}")
            raise

        # 3. 转换为 Numpy 并打平
        if hasattr(embedding, 'detach'):
            embedding = embedding.detach().cpu().numpy()
        
        embedding = embedding.flatten()
        logger.debug("说话人 embedding 提取完成, shape=%s", str(embedding.shape))
        
        return embedding
    
    def encode_batch(self, audio_paths: list) -> np.ndarray:
        """批量提取 embedding"""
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