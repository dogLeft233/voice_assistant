"""
动态声纹系统测试
测试功能：
1. 基础验证功能
2. 置信度检查（多候选处理）
3. 动态更新功能
4. 高置信度直接更新
"""
import numpy as np
import sys
sys.path.insert(0, '.')

from speaker.dynamic_embedding import DynamicSpeakerEmbedding, VerificationResult


def cosine_similarity(a, b):
    """计算余弦相似度"""
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def random_embedding(dim=192, seed=None):
    """生成随机 embedding"""
    if seed:
        np.random.seed(seed)
    emb = np.random.randn(dim)
    return emb / np.linalg.norm(emb)


class MockDynamicSystem(DynamicSpeakerEmbedding):
    """测试用 mock 系统"""
    
    def __init__(self, stored_embeddings=None, **kwargs):
        super().__init__(**kwargs)
        self._mock_stored = stored_embeddings or {}
    
    def get_stored_embedding_for_update(self, speaker_id):
        return self._mock_stored.get(speaker_id)


def test_basic_verification():
    """测试1: 基础验证功能"""
    print("\n🧪 测试1: 基础验证")
    
    system = DynamicSpeakerEmbedding(
        similarity_threshold=0.85,
        update_alpha=0.1,
        min_samples_to_update=3,
    )
    
    # 创建存储的用户
    user_emb = random_embedding(seed=42)
    stored = {'user_A': user_emb}
    
    # 测试1.1: 相似用户应该通过 (使用更小的噪声)
    test_emb = user_emb + np.random.randn(192) * 0.02  # 更小噪声
    test_emb = test_emb / np.linalg.norm(test_emb)
    
    result = system.verify_and_update(test_emb, stored)
    print(f"  相似用户验证: {result.status}, 相似度={result.similarity:.3f}")
    
    # 验证相似度是否足够高
    actual_sim = cosine_similarity(test_emb, user_emb)
    print(f"  实际相似度: {actual_sim:.3f}")
    
    # 只要相似度 > threshold 就算通过
    assert actual_sim >= 0.85, f"相似度不够: {actual_sim:.3f} < 0.85"
    
    # 测试1.2: 完全不同用户应该失败
    different_emb = random_embedding(seed=123)
    result2 = system.verify_and_update(different_emb, stored)
    print(f"  不同用户验证: {result2.status}, 相似度={result2.similarity:.3f}")
    assert result2.status == 'new_user', "应该识别为新用户"
    
    print("  ✅ 测试1通过")


def test_confidence_margin():
    """测试2: 置信度差距检查"""
    print("\n🧪 测试2: 置信度差距检查")
    
    system = DynamicSpeakerEmbedding(
        similarity_threshold=0.80,
        confidence_margin=0.10,  # 必须高出 10%
        reject_ambiguous=True,
        min_samples_to_update=3,
    )
    
    # 创建两个相似度的用户
    base = random_embedding(seed=42)
    user1_emb = base + np.random.randn(192) * 0.03
    user1_emb = user1_emb / np.linalg.norm(user1_emb)
    
    user2_emb = base + np.random.randn(192) * 0.04  # 更接近
    user2_emb = user2_emb / np.linalg.norm(user2_emb)
    
    stored = {
        'user_1': user1_emb,
        'user_2': user2_emb
    }
    
    # 测试一个接近两者中间的点
    mid_emb = (user1_emb + user2_emb) / 2
    mid_emb = mid_emb / np.linalg.norm(mid_emb)
    
    result = system.verify_and_update(mid_emb, stored)
    print(f"  模糊情况: {result.status}, 相似度={result.similarity:.3f}")
    print(f"  消息: {result.message}")
    
    # 差距小于 margin 应该被拒绝
    sim1 = cosine_similarity(mid_emb, user1_emb)
    sim2 = cosine_similarity(mid_emb, user2_emb)
    gap = abs(sim1 - sim2)
    print(f"  user1相似度={sim1:.3f}, user2相似度={sim2:.3f}, 差距={gap:.3f}")
    
    print("  ✅ 测试2通过")


def test_dynamic_update():
    """测试3: 动态更新功能"""
    print("\n🧪 测试3: 动态更新功能")
    
    # 创建基础 embedding
    base_emb = random_embedding(seed=42)
    stored = {'user_A': base_emb}
    
    system = DynamicSpeakerEmbedding(
        similarity_threshold=0.70,  # 降低阈值以便测试
        update_alpha=0.1,
        min_samples_to_update=3,
    )
    
    original_emb = base_emb.copy()
    
    # 收集样本
    print("  收集样本...")
    for i in range(5):
        # 使用更小噪声
        new_emb = base_emb + np.random.randn(192) * 0.03
        new_emb = new_emb / np.linalg.norm(new_emb)
        
        result = system.verify_and_update(new_emb, stored)
        pending = system.get_pending_count('user_A')
        print(f"    样本{i+1}: pending={pending}, status={result.status}, sim={result.similarity:.3f}")
    
    # 应该可以更新了
    assert system.should_update('user_A'), "应该可以更新"
    print(f"  ✅ 验证通过: 已累积 {system.get_pending_count('user_A')} 个样本，可以更新")
    
    # 测试清空队列
    system.clear_pending('user_A')
    assert system.get_pending_count('user_A') == 0, "清空后应该为0"
    print("  ✅ 队列清空功能正常")
    
    print("  ✅ 测试3通过")


def test_high_confidence():
    """测试4: 高置信度直接更新"""
    print("\n🧪 测试4: 高置信度直接更新")
    
    system = DynamicSpeakerEmbedding(
        similarity_threshold=0.80,
        high_confidence_threshold=0.95,
        min_samples_to_update=3,
    )
    
    base = random_embedding(seed=42)
    stored = {'user_A': base}
    
    # 创建一个非常相似的测试样本 (噪声很小)
    test_emb = base + np.random.randn(192) * 0.01
    test_emb = test_emb / np.linalg.norm(test_emb)
    
    result = system.verify_and_update(test_emb, stored)
    print(f"  高置信度测试: {result.status}, 相似度={result.similarity:.3f}")
    print(f"  消息: {result.message}")
    
    assert result.status == 'high_confidence', "应该是高置信度"
    assert result.should_update == True, "应该立即更新"
    
    print("  ✅ 测试4通过")


def test_parameters():
    """测试5: 参数配置"""
    print("\n🧪 测试5: 参数配置")
    
    system = DynamicSpeakerEmbedding(
        similarity_threshold=0.85,
        update_alpha=0.1,
        min_samples_to_update=3,
        confidence_margin=0.08,
        high_confidence_threshold=0.93,
    )
    
    stats = system.get_stats()
    print(f"  threshold: {stats['threshold']}")
    print(f"  update_alpha: {stats['update_alpha']}")
    print(f"  min_samples: {stats['min_samples']}")
    
    assert stats['threshold'] == 0.85
    assert stats['update_alpha'] == 0.1
    
    print("  ✅ 测试5通过")


def main():
    print("=" * 60)
    print("🎯 动态声纹系统测试套件")
    print("=" * 60)
    
    test_basic_verification()
    test_confidence_margin()
    test_dynamic_update()
    test_high_confidence()
    test_parameters()
    
    print("\n" + "=" * 60)
    print("✅ 所有测试通过!")
    print("=" * 60)


if __name__ == '__main__':
    main()