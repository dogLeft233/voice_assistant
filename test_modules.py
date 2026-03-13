#!/usr/bin/env python3
"""
后端模块独立测试脚本
按模块逐个测试
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import settings


def test_config():
    """测试配置模块"""
    print("\n" + "="*50)
    print("测试 1: 配置模块")
    print("="*50)
    
    print(f"  采样率: {settings.AudioConfig.SAMPLE_RATE}")
    print(f"  VAD模式: {settings.VADConfig.MODE}")
    print(f"  Whisper模型: {settings.ASRConfig.MODEL}")
    print(f"  LLM Provider: {settings.LLMConfig.PROVIDER}")
    print(f"  TTS引擎: {settings.TTSConfig.ENGINE}")
    print("✅ 配置模块 OK")
    return True


def test_vad(wav_file: str = None):
    """测试 VAD 模块
    
    Args:
        wav_file: 可选的 wav 文件路径，输入则进行文件处理测试
    """
    print("\n" + "="*50)
    print("测试 2: VAD 语音活动检测")
    print("="*50)
    
    from audio.vad import VADDetector
    
    vad = VADDetector(mode=2)
    
    # 生成测试音频帧
    sample_rate = 16000
    frame_size = int(sample_rate * 10 / 1000) * 2  # 10ms, 16-bit
    
    silent_frame = b'\x00' * frame_size
    speech_frame = b'\xff' * frame_size
    
    print(f"  采样率: {vad.sample_rate} Hz")
    print(f"  帧长: {vad.frame_duration} ms")
    print(f"  静音帧检测: {vad.is_speech(silent_frame)}")
    print(f"  语音帧检测: {vad.is_speech(speech_frame)}")
    
    # 测试片段分割
    test_frames = [silent_frame] * 20 + [speech_frame] * 30 + [silent_frame] * 10
    segments = vad.get_speech_segments(test_frames)
    print(f"  检测到的语音片段: {segments}")
    
    # 文件处理测试
    if wav_file:
        import os
        if os.path.exists(wav_file):
            print(f"  处理文件: {wav_file}")
            result = vad.process_wav_file(wav_file)
            print(f"  处理结果: {result['status']}")
            print(f"  输出文件: {result['output']}")
            print(f"  原始帧数: {result['original_frames']}")
            print(f"  输出帧数: {result['output_frames']}")
            print(f"  压缩率: {result['reduction']}")
        else:
            print(f"  ⚠️ 文件不存在: {wav_file}")
    
    print("✅ VAD 模块 OK")
    return True


def test_asr(wav_file: str = None):
    """测试 ASR 模块
    
    Args:
        wav_file: 可选的 wav 文件路径，输入则进行转写测试
    """
    print("\n" + "="*50)
    print("测试 3: ASR 语音识别 (Whisper)")
    print("="*50)
    
    from asr.whisper_asr import WhisperASR
    
    # 使用最小的 tiny 模型测试
    asr = WhisperASR(model_name="tiny", device="cpu")
    print(f"  模型: {asr.model_name}")
    print(f"  设备: {asr.device}")
    
    # 加载模型
    print("  加载模型中...")
    asr.load_model()
    print("  ✅ 模型加载成功")
    
    # 检查模型文件下载
    print(f"  模型已加载: {asr.is_loaded}")
    
    # 文件转写测试
    if wav_file:
        import os
        if os.path.exists(wav_file):
            print(f"\n  转写文件: {wav_file}")
            result = asr.transcribe(wav_file)
            text = result['text'].strip()
            print(f"  识别结果: {text or '(无文字)'}")
            if text:
                print(f"  语言: {result.get('language', 'unknown')}")
        else:
            print(f"  ⚠️ 文件不存在: {wav_file}")
    
    print("✅ ASR 模块 OK")
    return True


def test_speaker():
    """测试说话人识别模块"""
    print("\n" + "="*50)
    print("测试 4: 说话人识别 (SpeechBrain)")
    print("="*50)
    
    from speaker.speaker_encoder import SpeakerEncoder, SpeakerDatabase
    
    # 测试编码器
    encoder = SpeakerEncoder(device="cpu")
    print(f"  模型源: {encoder.model_source}")
    print(f"  设备: {encoder.device}")
    
    print("  加载模型中...")
    encoder.load_model()
    print("  ✅ 模型加载成功")
    
    # 测试数据库
    db = SpeakerDatabase()
    print(f"  已注册说话人: {len(db.speakers)}")
    print("✅ 说话人识别模块 OK")
    return True


def test_dialogue():
    """测试对话管理模块"""
    print("\n" + "="*50)
    print("测试 5: 对话管理")
    print("="*50)
    
    from dialogue.manager import DialogueManager, LLMClient
    import tempfile
    import shutil
    
    # 临时目录
    tmpdir = tempfile.mkdtemp()
    
    try:
        # 测试对话管理器
        manager = DialogueManager(data_dir=tmpdir)
        
        # 添加测试消息
        manager.add_message("test_user", "user", "你好")
        manager.add_message("test_user", "assistant", "你好！有什么可以帮你的？")
        
        history = manager.get_history("test_user")
        print(f"  对话历史: {len(history)} 条")
        
        # 测试 LLM 客户端 (仅初始化)
        llm = LLMClient(
            provider=settings.LLMConfig.PROVIDER,
            model=settings.LLMConfig.MODEL
        )
        print(f"  LLM Provider: {llm.provider}")
        print(f"  LLM Model: {llm.model}")
        
        print("✅ 对话管理模块 OK")
        return True
    finally:
        shutil.rmtree(tmpdir)


def test_tts():
    """测试 TTS 模块"""
    print("\n" + "="*50)
    print("测试 6: TTS 语音合成")
    print("="*50)
    
    from tts.tts_engine import EdgeTTSEngine
    import tempfile
    import shutil
    
    tmpdir = tempfile.mkdtemp()
    
    try:
        tts = EdgeTTSEngine()
        print(f"  引擎类型: Edge TTS")
        
        # 测试合成
        test_text = "你好，我是语音助手"
        output_path = os.path.join(tmpdir, "test_output.wav")
        
        print(f"  测试文本: {test_text}")
        print("  合成中...")
        
        import asyncio
        asyncio.run(tts.synthesize(test_text, output_path))
        
        if Path(output_path).exists():
            size = Path(output_path).stat().st_size
            print(f"  ✅ 合成成功, 文件大小: {size} bytes")
        
        print("✅ TTS 模块 OK")
        return True
    except Exception as e:
        print(f"  ❌ TTS 测试失败: {e}")
        return False
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_full_pipeline():
    """测试完整流程（需要真实音频文件）"""
    print("\n" + "="*50)
    print("测试 7: 完整流程测试")
    print("="*50)
    
    print("提示: 完整流程需要真实的音频文件进行测试")
    print("使用以下命令测试:")
    print("  python -m voice_assistant.main --mode interactive --audio path/to/audio.wav")
    print()
    return True


def main():
    parser = argparse.ArgumentParser(description="后端模块测试")
    parser.add_argument("--module", "-m", choices=[
        "config", "vad", "asr", "speaker", "dialogue", "tts", "all"
    ], default="all", help="要测试的模块")
    parser.add_argument("--skip-download", action="store_true", help="跳过模型下载")
    parser.add_argument("--wav", "-w", help="VAD测试用的wav文件路径")
    
    args = parser.parse_args()
    
    results = {}
    
    tests = {
        "config": test_config,
        "vad": test_vad,
        "asr": test_asr,
        "speaker": test_speaker,
        "dialogue": test_dialogue,
        "tts": test_tts,
    }
    
    if args.module == "all":
        for name, test_fn in tests.items():
            try:
                if name in ("vad", "asr") and args.wav:
                    results[name] = test_fn(args.wav)
                else:
                    results[name] = test_fn()
            except Exception as e:
                print(f"❌ {name} 测试失败: {e}")
                results[name] = False
    else:
        name = args.module
        try:
            if name in ("vad", "asr") and args.wav:
                results[name] = tests[name](args.wav)
            else:
                results[name] = tests[name]()
        except Exception as e:
            print(f"❌ {name} 测试失败: {e}")
            results[name] = False
    
    # 汇总
    print("\n" + "="*50)
    print("测试结果汇总")
    print("="*50)
    for name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {name}: {status}")
    
    all_pass = all(results.values())
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    import os
    main()