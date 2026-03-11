#!/usr/bin/env python3
"""
SiliconFlow TTS One-Shot Voice Cloning 测试脚本
测试能否通过传入音频样本来克隆声音
"""
import os
import sys
import json
import base64
import requests
from pathlib import Path
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# API 配置
API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
BASE_URL = "https://api.siliconflow.cn/v1"

# 测试音频样本（使用 SiliconFlow 提供的示例音频）
SAMPLE_AUDIO_URL = "https://sf-maas-uat-prod.oss-cn-shanghai.aliyuncs.com/voice_template/fish_audio-Charles.mp3"
SAMPLE_TEXT = "他又躺在那里，眼睛闭着，仍然沉浸在梦境的气氛里。那是个庞杂而亮堂的梦"

# 测试文本
TEST_TEXTS = [
    "你好，我是语音助手。",
    "今天天气真不错！",
    "Hello, how are you today?",
    "[S1]你好，今天过得怎么样？[S2]很好，谢谢关心！"
]


def download_audio(url: str) -> bytes:
    """下载音频文件"""
    print(f"下载示例音频: {url}")
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.content


def audio_to_base64(audio_data: bytes, mime_type: str = "audio/mpeg") -> str:
    """将音频转为 Base64"""
    return f"data:{mime_type};base64,{base64.b64encode(audio_data).decode('utf-8')}"


def test_tts_with_references():
    """测试使用 references 参数的 one-shot 克隆"""
    print("\n" + "="*60)
    print("测试 1: 使用 references 参数 (One-shot 克隆)")
    print("="*60)
    
    url = f"{BASE_URL}/audio/speech"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    # 下载示例音频
    audio_data = download_audio(SAMPLE_AUDIO_URL)
    audio_b64 = audio_to_base64(audio_data)
    
    payload = {
        "model": "fnlp/MOSS-TTSD-v0.5",
        "input": TEST_TEXTS[0],
        "stream": True,
        "references": [
            {
                "audio": audio_b64,
                "text": SAMPLE_TEXT
            }
        ],
        "response_format": "mp3",
        "speed": 1.0,
        "gain": 0.0
    }
    
    print(f"模型: {payload['model']}")
    print(f"测试文本: {payload['input']}")
    print(f"参考音频: {SAMPLE_AUDIO_URL}")
    print(f"参考文本: {SAMPLE_TEXT[:30]}...")
    
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=60)
        
        if response.status_code == 200:
            # 保存音频
            output_path = Path("output_clone.mp3")
            with open(output_path, "wb") as f:
                f.write(response.content)
            print(f"✅ 成功! 音频已保存到: {output_path}")
            print(f"   文件大小: {len(response.content)} bytes")
            return True
        else:
            print(f"❌ 失败: {response.status_code}")
            print(f"   错误: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ 异常: {e}")
        return False


def test_upload_voice():
    """测试上传自定义音色"""
    print("\n" + "="*60)
    print("测试 2: 上传自定义音色")
    print("="*60)
    
    url = f"{BASE_URL}/uploads/audio/voice"
    headers = {
        "Authorization": f"Bearer {API_KEY}"
    }
    
    # 下载示例音频
    audio_data = download_audio(SAMPLE_AUDIO_URL)
    
    # 创建临时文件
    temp_file = Path("temp_sample.mp3")
    with open(temp_file, "wb") as f:
        f.write(audio_data)
    
    files = {
        "file": open(temp_file, "rb")
    }
    data = {
        "model": "FunAudioLLM/CosyVoice2-0.5B",
        "customName": "test_voice_cloning",
        "text": SAMPLE_TEXT
    }
    
    print(f"模型: {data['model']}")
    print(f"音色名称: {data['customName']}")
    print(f"参考文本: {SAMPLE_TEXT[:30]}...")
    
    try:
        response = requests.post(url, files=files, data=data, headers=headers, timeout=60)
        
        if response.status_code == 200:
            result = response.json()
            voice_uri = result.get("uri", "")
            print(f"✅ 上传成功!")
            print(f"   Voice URI: {voice_uri}")
            
            # 清理临时文件
            temp_file.unlink()
            return voice_uri
        else:
            print(f"❌ 失败: {response.status_code}")
            print(f"   错误: {response.text}")
            temp_file.unlink()
            return None
            
    except Exception as e:
        print(f"❌ 异常: {e}")
        if temp_file.exists():
            temp_file.unlink()
        return None


def test_tts_with_custom_voice(voice_uri: str):
    """测试使用自定义音色"""
    print("\n" + "="*60)
    print("测试 3: 使用上传的自定义音色")
    print("="*60)
    
    if not voice_uri:
        print("❌ 没有有效的 voice URI")
        return False
    
    url = f"{BASE_URL}/audio/speech"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "FunAudioLLM/CosyVoice2-0.5B",
        "input": TEST_TEXTS[0],
        "voice": voice_uri,
        "stream": True,
        "response_format": "mp3"
    }
    
    print(f"模型: {payload['model']}")
    print(f"测试文本: {payload['input']}")
    print(f"Voice URI: {voice_uri}")
    
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=60)
        
        if response.status_code == 200:
            output_path = Path("output_custom_voice.mp3")
            with open(output_path, "wb") as f:
                f.write(response.content)
            print(f"✅ 成功! 音频已保存到: {output_path}")
            print(f"   文件大小: {len(response.content)} bytes")
            return True
        else:
            print(f"❌ 失败: {response.status_code}")
            print(f"   错误: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ 异常: {e}")
        return False


def test_list_voices():
    """测试列出用户音色"""
    print("\n" + "="*60)
    print("测试 4: 列出用户音色")
    print("="*60)
    
    url = f"{BASE_URL}/audio/voice/list"
    headers = {
        "Authorization": f"Bearer {API_KEY}"
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            voices = result.get("data", [])
            print(f"✅ 成功! 共 {len(voices)} 个自定义音色:")
            for v in voices:
                print(f"   - {v.get('uri', 'N/A')}: {v.get('custom_name', 'N/A')}")
            return voices
        else:
            print(f"❌ 失败: {response.status_code}")
            print(f"   错误: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ 异常: {e}")
        return None


def main():
    print("="*60)
    print("SiliconFlow TTS One-Shot Voice Cloning 测试")
    print("="*60)
    
    if not API_KEY:
        print("❌ 错误: 请设置 SILICONFLOW_API_KEY 环境变量")
        print("   在 .env 文件中添加: SILICONFLOW_API_KEY=your-api-key")
        print("   或从 https://cloud.siliconflow.cn/account/ak 获取")
        sys.exit(1)
    
    print(f"API Key: {API_KEY[:10]}...{API_KEY[-4:]}")
    
    results = {}
    
    # 测试 1: One-shot 克隆 (references)
    results["one_shot"] = test_tts_with_references()
    
    # 测试 2: 上传自定义音色
    voice_uri = test_upload_voice()
    results["upload"] = bool(voice_uri)
    
    # 测试 3: 使用自定义音色
    if voice_uri:
        results["custom_voice"] = test_tts_with_custom_voice(voice_uri)
    else:
        results["custom_voice"] = False
    
    # 测试 4: 列出音色
    results["list"] = test_list_voices() is not None
    
    # 汇总
    print("\n" + "="*60)
    print("测试结果汇总")
    print("="*60)
    for name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {name}: {status}")
    
    # 清理输出文件
    for f in ["output_clone.mp3", "output_custom_voice.mp3"]:
        path = Path(f)
        if path.exists() and path.stat().st_size < 1000:
            path.unlink()  # 删除失败的空文件
    
    print("\n注意: 需要实名认证才能使用自定义音色功能")


if __name__ == "__main__":
    main()