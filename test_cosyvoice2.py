#!/usr/bin/env python3
"""
CosyVoice2-0.5B TTS 测试脚本
测试 FunAudioLLM/CosyVoice2-0.5B 模型的语音合成性能

功能:
- 使用 SiliconFlow API 调用 CosyVoice2
- One-shot 声音克隆
- 测量延迟并保存音频
- 支持多种 TTS 引擎对比

使用方式:
    python test_cosyvoice2.py [siliconflow|edge|all]
"""
import os
import sys
import time
import base64
import json
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List

# 尝试导入可选依赖
try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
except ImportError:
    EDGE_TTS_AVAILABLE = False

import requests

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# 配置
MODEL_NAME = "FunAudioLLM/CosyVoice2-0.5B"
BASE_URL = "https://api.siliconflow.cn/v1"

# 从 .env 文件读取 API Key
env_file = PROJECT_ROOT / ".env"
if env_file.exists():
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                if "=" in line:
                    key, val = line.split("=", 1)
                    if key in ("SILICONFLOW_API_KEY", "OPENAI_API_KEY"):
                        os.environ.setdefault(key, val)

API_KEY = os.getenv("SILICONFLOW_API_KEY") or os.getenv("OPENAI_API_KEY")

# 测试音频
REFERENCE_AUDIO = PROJECT_ROOT / "reference.wav"
REFERENCE_TEXT = "你好，我们今天要讨论什么话题呢？"

# 测试文本
TEST_TEXTS = [
    "你好，我是你的语音助手。",
    "今天天气真不错，适合出去散步。",
    "请问有什么可以帮助你的吗？",
    "当然记得，你是吴克，喜欢当配音演员。",
    "人工智能技术正在改变我们的生活方式。"
]

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / "data" / "cosyvoice2_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_audio_base64(audio_path: Path) -> str:
    """加载音频文件并转换为 Base64"""
    with open(audio_path, "rb") as f:
        audio_data = f.read()
    
    # 自动检测 mime type
    suffix = audio_path.suffix.lower()
    mime_types = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".opus": "audio/opus",
        ".pcm": "audio/pcm"
    }
    mime_type = mime_types.get(suffix, "audio/wav")
    
    return f"data:{mime_type};base64,{base64.b64encode(audio_data).decode('utf-8')}"


def synthesize_cosyvoice(
    text: str,
    reference_audio: Path,
    reference_text: str,
    output_path: Path,
    speed: float = 1.0,
    stream: bool = True
) -> Dict:
    """
    使用 CosyVoice2 合成语音
    
    Returns:
        包含延迟信息的字典
    """
    url = f"{BASE_URL}/audio/speech"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    # 构建请求
    payload = {
        "model": MODEL_NAME,
        "input": text,
        "stream": stream,
        "response_format": "mp3",
        "speed": speed,
        "references": [
            {
                "audio": load_audio_base64(reference_audio),
                "text": reference_text
            }
        ]
    }
    
    # 计时
    start_time = time.time()
    
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=120)
        
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000
        
        if response.status_code == 200:
            # 保存音频
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(response.content)
            
            audio_size = len(response.content)
            
            return {
                "success": True,
                "output_path": str(output_path),
                "latency_ms": latency_ms,
                "audio_size_bytes": audio_size,
                "text_length": len(text),
                "status_code": response.status_code
            }
        else:
            return {
                "success": False,
                "error": response.text,
                "latency_ms": latency_ms,
                "status_code": response.status_code
            }
            
    except requests.RequestException as e:
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000
        
        return {
            "success": False,
            "error": str(e),
            "latency_ms": latency_ms,
            "status_code": None
        }


def run_test():
    """运行测试"""
    print("=" * 60)
    print("CosyVoice2-0.5B 性能测试")
    print("=" * 60)
    print(f"模型: {MODEL_NAME}")
    print(f"API: {BASE_URL}")
    print(f"参考音频: {REFERENCE_AUDIO}")
    print(f"参考文本: {REFERENCE_TEXT}")
    print(f"测试文本数: {len(TEST_TEXTS)}")
    print("=" * 60)
    
    # 检查参考音频
    if not REFERENCE_AUDIO.exists():
        print(f"❌ 参考音频不存在: {REFERENCE_AUDIO}")
        return
    
    print(f"\n✅ 参考音频已就绪: {REFERENCE_AUDIO}")
    print(f"   文件大小: {REFERENCE_AUDIO.stat().st_size / 1024:.1f} KB")
    
    # 运行测试
    results = []
    
    print("\n" + "-" * 60)
    print("开始测试...")
    print("-" * 60)
    
    for i, text in enumerate(TEST_TEXTS):
        print(f"\n[{i+1}/{len(TEST_TEXTS)}] {text[:30]}...")
        
        output_path = OUTPUT_DIR / f"output_{i+1:02d}.mp3"
        
        result = synthesize_cosyvoice(
            text=text,
            reference_audio=REFERENCE_AUDIO,
            reference_text=REFERENCE_TEXT,
            output_path=output_path
        )
        
        results.append({
            "index": i + 1,
            "text": text,
            **result
        })
        
        if result["success"]:
            print(f"   ✅ 成功!")
            print(f"   ⏱️ 延迟: {result['latency_ms']:.1f} ms")
            print(f"   💾 音频大小: {result['audio_size_bytes'] / 1024:.1f} KB")
            print(f"   📁 输出: {result['output_path']}")
        else:
            print(f"   ❌ 失败: {result.get('error', 'Unknown error')}")
            print(f"   ⏱️ 延迟: {result['latency_ms']:.1f} ms")
    
    # 统计结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    
    print(f"总测试数: {len(results)}")
    print(f"成功: {len(successful)}")
    print(f"失败: {len(failed)}")
    
    if successful:
        latencies = [r["latency_ms"] for r in successful]
        avg_latency = sum(latencies) / len(latencies)
        min_latency = min(latencies)
        max_latency = max(latencies)
        
        print(f"\n延迟统计 (ms):")
        print(f"  平均: {avg_latency:.1f}")
        print(f"  最小: {min_latency:.1f}")
        print(f"  最大: {max_latency:.1f}")
        
        # 计算音频时长（估算，假设128kbps）
        total_audio_size = sum(r["audio_size_bytes"] for r in successful)
        estimated_duration_sec = (total_audio_size * 8) / (128 * 1000)
        
        print(f"\n音频统计:")
        print(f"  总大小: {total_audio_size / 1024:.1f} KB")
        print(f"  估计总时长: {estimated_duration_sec:.1f} 秒")
        
        # 估算 RTF（假设平均语速）
        # 中文平均语速约 200-250 字/分钟，即 3-4 字/秒
        total_chars = sum(r["text_length"] for r in successful)
        # 假设 3字/秒，计算音频时长
        estimated_audio_duration = total_chars / 3.0
        
        if estimated_audio_duration > 0:
            rtf = avg_latency / 1000 / estimated_audio_duration
            print(f"  估计RTF: {rtf:.2f}")
    
    if failed:
        print(f"\n失败详情:")
        for r in failed:
            print(f"  [{r['index']}] {r.get('error', 'Unknown')}")
    
    # 保存结果到 JSON
    result_file = OUTPUT_DIR / f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(result_file, "w", encoding="utf-8") as f:
        # 转换结果以便 JSON 序列化
        json_results = []
        for r in results:
            json_results.append({
                "index": r["index"],
                "text": r["text"],
                "success": r["success"],
                "latency_ms": r["latency_ms"],
                "output_path": r.get("output_path"),
                "audio_size_bytes": r.get("audio_size_bytes"),
                "error": r.get("error")
            })
        
        summary = {
            "model": MODEL_NAME,
            "test_time": datetime.now().isoformat(),
            "total_tests": len(results),
            "successful": len(successful),
            "failed": len(failed),
            "avg_latency_ms": sum(latencies) / len(latencies) if successful else None,
            "min_latency_ms": min(latencies) if successful else None,
            "max_latency_ms": max(latencies) if successful else None,
            "results": json_results
        }
        
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n📄 详细结果已保存: {result_file}")
    
    return summary


# ============ Edge TTS 测试 ============

EDGE_VOICES = {
    "female": "zh-CN-XiaoxiaoNeural",
    "male": "zh-CN-YunxiNeural",
    "female_2": "zh-CN-YunyangNeural"
}


async def synthesize_edge_tts(
    text: str,
    output_path: Path,
    voice: str = "zh-CN-XiaoxiaoNeural",
    rate: str = "+0%",
    pitch: str = "+0Hz"
) -> Dict:
    """使用 Edge TTS 合成语音"""
    start_time = time.time()
    
    try:
        communicate = edge_tts.Communicate(text, voice=voice, rate=rate, pitch=pitch)
        await communicate.save(str(output_path))
        
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000
        
        return {
            "success": True,
            "output_path": str(output_path),
            "latency_ms": latency_ms,
            "audio_size_bytes": output_path.stat().st_size,
            "text_length": len(text),
            "voice": voice
        }
    except Exception as e:
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000
        
        return {
            "success": False,
            "error": str(e),
            "latency_ms": latency_ms
        }


async def run_edge_test(voice: str = "zh-CN-XiaoxiaoNeural"):
    """运行 Edge TTS 测试"""
    print("=" * 60)
    print(f"Edge TTS 测试 (voice: {voice})")
    print("=" * 60)
    
    results = []
    
    for i, text in enumerate(TEST_TEXTS):
        print(f"\n[{i+1}/{len(TEST_TEXTS)}] {text[:30]}...")
        
        output_path = OUTPUT_DIR / f"edge_{Path(voice).name}_{i+1:02d}.mp3"
        
        result = await synthesize_edge_tts(text, output_path, voice)
        
        results.append({
            "index": i + 1,
            "text": text,
            **result
        })
        
        if result["success"]:
            print(f"   ✅ 成功! 延迟: {result['latency_ms']:.1f} ms")
        else:
            print(f"   ❌ 失败: {result.get('error')}")
    
    # 汇总
    successful = [r for r in results if r["success"]]
    if successful:
        latencies = [r["latency_ms"] for r in successful]
        print(f"\n延迟统计: avg={sum(latencies)/len(latencies):.1f}ms, "
              f"min={min(latencies):.1f}ms, max={max(latencies):.1f}ms")
    
    return results


def run_all_tests():
    """运行所有引擎的测试"""
    print("\n" + "=" * 70)
    print("🧪 语音合成多引擎对比测试")
    print("=" * 70)
    
    all_results = {}
    
    # Edge TTS 测试
    if EDGE_TTS_AVAILABLE:
        print("\n\n" + "🍎 " + "=" * 60)
        edge_results = asyncio.run(run_edge_test())
        all_results["edge_tts"] = edge_results
    else:
        print("\n⚠️ edge-tts 未安装，跳过")
        print("   安装命令: uv pip install edge-tts")
    
    # SiliconFlow CosyVoice2 测试 (需要有效token)
    print("\n\n" + "🔷 " + "=" * 60)
    print("SiliconFlow CosyVoice2-0.5B")
    print("(注意: 需要账户有余额才能使用)")
    cosy_results = run_test()
    all_results["siliconflow_cosyvoice2"] = cosy_results
    
    # 打印对比摘要
    print("\n\n" + "=" * 70)
    print("📊 总对比结果")
    print("=" * 70)
    
    if "edge_tts" in all_results and all_results["edge_tts"]:
        edge_success = [r for r in all_results["edge_tts"] if r["success"]]
        if edge_success:
            edge_latencies = [r["latency_ms"] for r in edge_success]
            print(f"Edge TTS:      avg={sum(edge_latencies)/len(edge_latencies):.1f}ms "
                  f"({len(edge_success)}/{len(TEST_TEXTS)})")
    
    print("\n⚠️ SiliconFlow CosyVoice2: 需要充值后测试")
    print("   登录 https://siliconflow.cn 充值后，可使用 one-shot 声音克隆")
    
    return all_results


if __name__ == "__main__":
    # 解析命令行参数
    engine = sys.argv[1] if len(sys.argv) > 1 else "edge"
    
    if engine == "all":
        run_all_tests()
    elif engine == "edge":
        if EDGE_TTS_AVAILABLE:
            asyncio.run(run_edge_test())
        else:
            print("edge-tts 未安装，运行: uv pip install edge-tts")
    elif engine == "siliconflow":
        run_test()
    else:
        print(f"用法: python {sys.argv[0]} [siliconflow|edge|all]")