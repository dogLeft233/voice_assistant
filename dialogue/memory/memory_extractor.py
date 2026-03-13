"""
Memory Extractor Module
从对话中自动提取需要记忆的信息
"""
import json
import logging
from typing import List, Dict, Tuple, Optional

logger = logging.getLogger(__name__)


class MemoryExtractor:
    """记忆提取器 - 从对话中提取关键信息"""
    
    # 提取记忆的 Prompt 模板
    EXTRACT_PROMPT = """请从以下对话中提取需要长期记住的用户信息。

需要提取的信息类型：
- 姓名、称呼
- 偏好、爱好、习惯
- 重要约定、承诺
- 过敏、不适、禁忌
- 个人背景（职业、年龄等）
- 重要日期、事件
- 关系信息

对话：
{conversation}

请返回JSON格式的提取结果，格式如下：
{{
    "name": "如果提到姓名",
    "preferences": ["偏好1", "偏好2"],
    "important": ["重要信息1", "重要信息2"],
    "summary": "一句话概括对话主题（可选）"
}}

如果没有提取到任何需要记忆的信息，返回：{{}}

注意：只需要提取与用户相关的重要信息，不要提取对话内容本身。"""
    
    def __init__(self, llm_client=None):
        """
        初始化记忆提取器
        
        Args:
            llm_client: LLM 客户端（用于生成摘要）
        """
        self.llm_client = llm_client
        
        # 提取历史（用于去重）
        self._extracted: Dict[str, List[str]] = {}
    
    def extract(self, speaker_id: str, messages: List[Dict]) -> Dict:
        """
        从对话历史中提取记忆
        
        Args:
            speaker_id: 说话人ID
            messages: 对话消息列表 [{"role": "user/assistant", "content": "..."}]
            
        Returns:
            提取的记忆字典
        """
        if not self.llm_client:
            logger.warning("未配置 LLM 客户端，无法提取记忆")
            return {}
        
        # 构建对话文本
        conversation = self._format_conversation(messages)
        
        # 调用 LLM 提取
        try:
            result = self.llm_client.generate([
                {"role": "user", "content": self.EXTRACT_PROMPT.format(conversation=conversation)}
            ])
            
            # 解析 JSON
            extracted = self._parse_result(result)
            
            # 保存提取历史
            if speaker_id not in self._extracted:
                self._extracted[speaker_id] = []
            
            # 记录新的记忆
            new_memories = self._save_extracted(speaker_id, extracted)
            
            logger.info("记忆提取完成, speaker_id=%s, extracted=%s", 
                       speaker_id, list(extracted.keys()))
            
            return extracted
            
        except Exception as e:
            logger.error("记忆提取失败: %s", str(e))
            return {}
    
    def _format_conversation(self, messages: List[Dict]) -> str:
        """格式化对话为文本"""
        lines = []
        for msg in messages[-10:]:  # 只取最近10条
            role = "用户" if msg.get("role") == "user" else "助手"
            content = msg.get("content", "")[:200]  # 限制长度
            if content:
                lines.append(f"{role}：{content}")
        return "\n".join(lines)
    
    def _parse_result(self, result: str) -> Dict:
        """解析 LLM 返回的结果"""
        result = result.strip()
        
        try:
            # 处理可能的 markdown 代码块
            if "```json" in result:
                result = result.split("```json")[1].split("```")[0]
            elif "```" in result and "{" in result:
                # 尝试提取代码块内容
                parts = result.split("```")
                for part in parts:
                    if "{" in part:
                        result = part
                        break
            
            # 解析 JSON
            parsed = json.loads(result.strip())
            return parsed if parsed else {}
            
        except json.JSONDecodeError as e:
            logger.warning("解析记忆 JSON 失败: %s, result=%s", str(e), result[:100])
            return {}
    
    def _save_extracted(self, speaker_id: str, extracted: Dict) -> List[Tuple[str, str]]:
        """保存提取的记忆，返回新增的记忆"""
        new_memories = []
        
        # 名字
        if extracted.get("name"):
            name = extracted["name"]
            if name not in self._extracted[speaker_id]:
                self._extracted[speaker_id].append(name)
                new_memories.append(("name", name))
        
        # 偏好
        for pref in extracted.get("preferences", []):
            pref_str = f"偏好: {pref}"
            if pref_str not in self._extracted[speaker_id]:
                self._extracted[speaker_id].append(pref_str)
                new_memories.append(("preference", pref_str))
        
        # 重要信息
        for imp in extracted.get("important", []):
            imp_str = f"重要: {imp}"
            if imp_str not in self._extracted[speaker_id]:
                self._extracted[speaker_id].append(imp_str)
                new_memories.append(("important", imp_str))
        
        return new_memories
    
    def extract_and_update(
        self, 
        speaker_id: str, 
        messages: List[Dict],
        user_profile
    ) -> List[str]:
        """
        提取记忆并直接更新用户画像
        
        Args:
            speaker_id: 说话人ID
            messages: 对话消息列表
            user_profile: UserProfile 实例
            
        Returns:
            新增的记忆列表
        """
        # 提取
        extracted = self.extract(speaker_id, messages)
        
        if not extracted:
            return []
        
        new_memories = []
        
        # 更新名字
        if extracted.get("name"):
            user_profile.update_name(speaker_id, extracted["name"])
            new_memories.append(f"姓名: {extracted['name']}")
        
        # 添加偏好
        for pref in extracted.get("preferences", []):
            memory = f"偏好: {pref}"
            user_profile.add_memory(speaker_id, memory)
            new_memories.append(memory)
        
        # 添加重要信息
        for imp in extracted.get("important", []):
            memory = f"重要: {imp}"
            user_profile.add_memory(speaker_id, memory)
            new_memories.append(memory)
        
        logger.info("记忆已更新到用户画像, speaker_id=%s, new_memories=%s",
                   speaker_id, len(new_memories))
        
        return new_memories
    
    def should_extract(self, message_count: int, force: bool = False) -> bool:
        """
        判断是否应该提取记忆
        
        Args:
            message_count: 当前消息数量
            force: 强制提取
            
        Returns:
            是否提取
        """
        # 每5轮提取一次
        return force or (message_count > 0 and message_count % 5 == 0)
    
    def clear_history(self, speaker_id: str):
        """清除提取历史"""
        if speaker_id in self._extracted:
            del self._extracted[speaker_id]