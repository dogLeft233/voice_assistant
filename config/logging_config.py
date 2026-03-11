"""
Logging Configuration
统一的日志配置，使用 Python logging 最佳实践
"""
import logging
import logging.config
import sys
from pathlib import Path
from typing import Optional

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    json_format: bool = False
) -> None:
    """
    集中配置日志系统
    
    Args:
        level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: 日志文件路径，None 则不使用文件日志
        json_format: 是否使用 JSON 格式（生产环境推荐）
    """
    
    # 日志格式
    if json_format:
        # 生产环境：JSON 格式，便于日志收集和分析
        formatter = {
            "()": "pythonjsonlogger.jsonlogger.JsonFormatter",
            "format": "%(asctime)s %(name)s %(levelname)s %(message)s"
        }
    else:
        # 开发环境：人类可读格式
        formatter = {
            "format": "%(asctime)s [%(levelname)8s] %(name)-30s: %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S"
        }
    
    # 处理器配置
    handlers = {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "level": level,
            "stream": "ext://sys.stdout",
        }
    }
    
    if log_file:
        handlers["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "formatter": "standard",
            "level": level,
            "filename": str(LOGS_DIR / log_file),
            "maxBytes": 10 * 1024 * 1024,  # 10MB
            "backupCount": 5,
            "encoding": "utf-8",
        }
    
    # 日志配置字典
    LOGGING_CONFIG = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": formatter,
            "detailed": {
                "format": "%(asctime)s [%(levelname)8s] %(name)-30s "
                          "%(filename)s:%(lineno)d - %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S"
            }
        },
        "handlers": handlers,
        "root": {
            "handlers": list(handlers.keys()),
            "level": level,
            "propagate": False
        },
        # 为每个模块可以单独设置级别
        "loggers": {
            "voice_assistant": {
                "level": level,
                "handlers": list(handlers.keys()),
                "propagate": False
            },
            "uvicorn": {
                "level": "INFO",
                "handlers": ["console"],
                "propagate": False
            },
            "fastapi": {
                "level": "INFO", 
                "handlers": ["console"],
                "propagate": False
            }
        }
    }
    
    logging.config.dictConfig(LOGGING_CONFIG)


def get_logger(name: str) -> logging.Logger:
    """
    获取模块 Logger
    
    使用 __name__ 调用: logger = get_logger(__name__)
    
    Args:
        name: 模块名称，通常使用 __name__
        
    Returns:
        配置好的 Logger 实例
    """
    return logging.getLogger(name)


# 默认配置
DEFAULT_LOG_FILE = "assistant.log"
DEFAULT_LEVEL = "INFO"

# 预配置的 logger 获取函数
def get_module_logger(module_name: str) -> logging.Logger:
    """为模块获取 logger，名称格式: voice_assistant.module_name"""
    return logging.getLogger(f"voice_assistant.{module_name}")


# 便捷函数：在模块中快速获取 logger
# from config.logging_config import logger
# logger = logger(__name__)  # 自动使用模块名
def logger(name: str) -> logging.Logger:
    """快速获取模块 logger 的便捷函数"""
    return logging.getLogger(name)


# ============================================================================
# 最佳实践示例
# ============================================================================
"""
在模块中使用 logging（遵循最佳实践）:

# 1. 每个模块使用 __name__ 获取 logger
import logging
logger = logging.getLogger(__name__)

def process_audio(audio_path: str):
    # 2. 使用正确的日志级别
    logger.info("开始处理音频", audio_path=audio_path)
    
    try:
        # 3. 使用 logger.exception 记录异常（自动包含堆栈跟踪）
        result = do_processing(audio_path)
        logger.debug("处理结果", result=result)
        return result
    except Exception as e:
        # 4. 异常信息要包含上下文
        logger.exception("音频处理失败", audio_path=audio_path, error=str(e))
        raise

# 5. 使用占位符而非 f-string（避免不必要的字符串格式化）
# ❌ logger.error(f"User {user_id} not found")
# ✅ logger.error("User %s not found", user_id)
"""