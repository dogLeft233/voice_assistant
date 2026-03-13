"""
Short-Term Memory Module
短期记忆管理：最近 N 条消息完整 + 更早消息摘要
"""
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class ShortTermMemory:
    """短期记忆管理器"""
    
    def __init__(
        self,
        max_recent: int = 5,           # 保留最近N条完整消息
        summary_threshold: int = 10,   # 超过多少条消息开始摘要
        summarizer=None                # LLM 客户端（可选）
    ):
        """
        初始化短期记忆
        
        Args:
            max_recent: 最近N条消息保持完整
            summary_threshold: 超过此数量触发摘要
            summarizer: LLM 客户端（用于生成摘要）
        """
        self.max_recent = max_recent
        self.summary_threshold = summary_threshold
        self.summarizer = summarizer
        
        # 对话历史（消息列表）
        self.messages: List[Dict] = []
        
        # 摘要（当消息过多时）
        self.summary: Optional[str] = None
        
        logger.info("ShortTermMemory 初始化, max_recent=%s, summary_threshold=%s", 
                   max_recent, summary_threshold)
    
    def add_message(self, role: str, content: str):
        """添加消息"""
        self.messages.append({
            "role": role,
            "content": content
        })
        
        # 检查是否需要摘要
        if self.summarizer and len(self.messages) > self.summary_threshold:
            self._maybe_summarize()
        
        logger.debug("消息已添加, role=%s, content_length=%s, total_messages=%s",
                    role, len(content), len(self.messages))
    
    def _maybe_summarize(self):
        """尝试生成摘要"""
        # 只在还没摘要或消息已经积累了很多新内容时才摘要
        if self.summary is None or len(self.messages) > self.summary_threshold + 5:
            try:
                self._generate_summary()
            except Exception as e:
                logger.warning("生成摘要失败: %s", str(e))
    
    def _generate_summary(self):
        """用 LLM 生成摘要"""
        if not self.summarizer:
            return
        
        # 取需要摘要的消息（不包含最近的和已有的摘要）
        start_idx = max(0, len(self.messages) - self.summary_threshold - self.max_recent)
        messages_to_summarize = self.messages[start_idx:-self.max_recent] if self.max_recent > 0 else self.messages[start_idx:]
        
        if not messages_to_summarize:
            return
        
        # 构建摘要提示
        conversation_text = "\n".join([
            f"{msg['role']}: {msg['content'][:100]}..." 
            if len(msg['content']) > 100 else f"{msg['role']}: {msg['content']}"
            for msg in messages_to_summarize
        ])
        
        prompt = f"""请用简洁的中文概括以下对话的要点（不超过50字）：

{conversation_text}

摘要："""
        
        try:
            result = self.summarizer.generate([
                {"role": "user", "content": prompt}
            ])
            self.summary = result.strip()
            logger.info("摘要生成成功, summary_length=%s", len(self.summary))
        except Exception as e:
            logger.error("摘要生成失败: %s", str(e))
    
    def get_context(self) -> List[Dict]:
        """
        获取用于 LLM 的上下文
        
        Returns:
            消息列表 [system, summary?, messages...]
        """
        context = []
        
        # 添加摘要（如果有）
        if self.summary:
            context.append({
                "role": "system",
                "content": f"之前对话的摘要：{self.summary}"
            })
        
        # 添加最近的消息
        if self.max_recent > 0:
            recent = self.messages[-self.max_recent:]
            context.extend(recent)
        else:
            context.extend(self.messages)
        
        return context
    
    def get_full_history(self) -> List[Dict]:
        """获取完整历史"""
        return self.messages.copy()
    
    def clear(self):
        """清空记忆"""
        self.messages.clear()
        self.summary = None
        logger.info("短期记忆已清空")
    
    @property
    def message_count(self) -> int:
        return len(self.messages)
    
    @property
    def has_summary(self) -> bool:
        return self.summary is not None