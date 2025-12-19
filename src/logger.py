"""
Logging utility for the Analog Circuit Design Agent.
Saves intermediate outputs (prompts and contexts) to local files for debugging and observability.
"""

import os
from datetime import datetime
from pathlib import Path

from config import get_config

# ============================================================
# BASE DIRECTORIES (从 config 获取)
# ============================================================

# 获取全局配置
_config = get_config()

# 使用 config 中的 logs_dir (位于 workspace/logs)
BASE_LOG_DIR = Path(_config.logs_dir)
PROMPTS_DIR = BASE_LOG_DIR / "prompts"
CONTEXTS_DIR = BASE_LOG_DIR / "contexts"
VISION_DIR = BASE_LOG_DIR / "vision"


def setup_logging() -> None:
    """
    Ensure logging directories exist.
    Creates workspace/logs/prompts, workspace/logs/contexts, and workspace/logs/vision if they don't exist.
    """
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    CONTEXTS_DIR.mkdir(parents=True, exist_ok=True)
    VISION_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Logger] Logging directories initialized:")
    print(f"         - Prompts: {PROMPTS_DIR.absolute()}")
    print(f"         - Contexts: {CONTEXTS_DIR.absolute()}")
    print(f"         - Vision: {VISION_DIR.absolute()}")


def save_log(category: str, filename_prefix: str, content: str) -> str:
    """
    Save content to a timestamped log file.
    
    Args:
        category: Either "prompts" or "contexts"
        filename_prefix: Prefix for the filename (e.g., "retrieve_node", "generate_node")
        content: The content to write to the file
        
    Returns:
        The full path to the saved file
    """
    # Determine directory based on category
    if category == "prompts":
        log_dir = PROMPTS_DIR
    elif category == "contexts":
        log_dir = CONTEXTS_DIR
    elif category == "vision":
        log_dir = VISION_DIR
    else:
        raise ValueError(f"Invalid category: {category}. Must be 'prompts', 'contexts', or 'vision'.")
    
    # Ensure directory exists
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate timestamp-based filename: YYYYMMDD_HHMMSS_{prefix}.txt
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{filename_prefix}.txt"
    filepath = log_dir / filename
    
    # Write content to file
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    
    # Print confirmation message
    print(f"[Logger] Saved {category} to {filepath}")
    
    return str(filepath)


def format_messages_to_string(messages) -> str:
    """
    Convert LangChain message objects to a readable string format.
    
    Args:
        messages: List of LangChain message objects (SystemMessage, HumanMessage, etc.)
        
    Returns:
        Formatted string representation of the messages
    """
    formatted_parts = []
    
    for msg in messages:
        # Get the message type from the class name or type attribute
        msg_type = msg.__class__.__name__.replace("Message", "").upper()
        
        # Handle different message types
        if hasattr(msg, 'type'):
            msg_type = msg.type.upper()
        
        # Map common types
        type_mapping = {
            "SYSTEM": "SYSTEM",
            "HUMAN": "USER",
            "AI": "ASSISTANT",
            "ASSISTANT": "ASSISTANT",
            "SYSTEMMESSAGE": "SYSTEM",
            "HUMANMESSAGE": "USER",
            "AIMESSAGE": "ASSISTANT",
        }
        msg_type = type_mapping.get(msg_type, msg_type)
        
        # Get the content
        content = msg.content if hasattr(msg, 'content') else str(msg)
        
        # Format the message
        formatted_parts.append(f"[{msg_type}]:\n{content}")
    
    return "\n\n" + "="*60 + "\n\n".join(formatted_parts)
