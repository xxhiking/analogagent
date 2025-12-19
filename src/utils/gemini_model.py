"""
Gemini 多模态聊天模型封装
负责与 Gemini-2.x 系列模型进行文本/图像混合对话。
"""
import os
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class GeminiConfig:
    """Gemini配置类"""
    api_key: str
    model: str = "gemini-2.0-flash-exp"
    max_output_tokens: int = 8192
    temperature: float = 0.7
    
    @classmethod
    def from_env(cls) -> "GeminiConfig":
        """从环境变量加载配置"""
        api_key = os.getenv("GEMINI_API_KEY", "")
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp")
        
        if not api_key:
            raise ValueError("GEMINI_API_KEY 未设置在 .env 文件中")
        
        return cls(api_key=api_key, model=model)


class GeminiChatModel:
    """Gemini 聊天模型封装类（支持多模态输入）"""

    def __init__(self, config: Optional[GeminiConfig] = None):
        """
        初始化Gemini模型
        
        Args:
            config: Gemini配置对象，如果为None则从环境变量加载
        """
        if config is None:
            config = GeminiConfig.from_env()
        
        self.config = config
        self.model = None
        self._initialized = False
        
        # 延迟初始化
        self._init_model()
    
    def _init_model(self):
        """初始化Gemini模型"""
        try:
            import google.generativeai as genai
            
            genai.configure(api_key=self.config.api_key)
            
            generation_config = {
                "max_output_tokens": self.config.max_output_tokens,
                "temperature": self.config.temperature,
            }
            
            self.model = genai.GenerativeModel(
                self.config.model,
                generation_config=generation_config
            )
            
            self._initialized = True
            print(f"[GeminiChatModel] ✓ 初始化成功 (模型: {self.config.model})")
            
        except ImportError:
            print("[GeminiChatModel] ⚠ google-generativeai 未安装")
            print("  安装命令: pip install google-generativeai")
            self._initialized = False
        except Exception as e:
            print(f"[GeminiChatModel] ⚠ 初始化失败: {e}")
            self._initialized = False

    def chat(self, message: str) -> str:
        """
        纯文本对话
        
        Args:
            message: 用户消息
            
        Returns:
            AI回复文本
        """
        if not self._initialized or self.model is None:
            return "[GeminiChatModel] 模型未初始化"
        
        try:
            resp = self.model.generate_content(message)
            return resp.text or ""
        except Exception as e:
            return f"[Gemini 对话出错]: {e}"

    def chat_with_images(
        self,
        prompt: str,
        image_paths: List[str],
    ) -> str:
        """
        带图片的多模态对话
        
        Args:
            prompt: 文字指令 + 上下文
            image_paths: 本地图片路径列表 (PNG/JPG)
            
        Returns:
            AI回复文本
        """
        if not self._initialized or self.model is None:
            return "[GeminiChatModel] 模型未初始化"
        
        parts: List = [prompt]
        
        for p in image_paths:
            try:
                path = Path(p)
                if not path.exists():
                    print(f"[GeminiChatModel] 图片不存在: {p}")
                    continue
                    
                data = path.read_bytes()
                
                # 根据扩展名确定MIME类型
                ext = path.suffix.lower()
                mime_type = {
                    '.png': 'image/png',
                    '.jpg': 'image/jpeg',
                    '.jpeg': 'image/jpeg',
                    '.gif': 'image/gif',
                    '.webp': 'image/webp'
                }.get(ext, 'image/png')
                
                parts.append({
                    "mime_type": mime_type,
                    "data": data,
                })
            except Exception as e:
                print(f"[GeminiChatModel] 读取图片失败 {p}: {e}")
                continue

        try:
            resp = self.model.generate_content(parts)
            return resp.text or ""
        except Exception as e:
            return f"[Gemini 多模态对话出错]: {e}"

    def is_available(self) -> bool:
        """检查模型是否可用"""
        return self._initialized and self.model is not None


# 单例模式
_gemini_instance: Optional[GeminiChatModel] = None


def get_gemini_model() -> GeminiChatModel:
    """获取Gemini模型单例"""
    global _gemini_instance
    if _gemini_instance is None:
        _gemini_instance = GeminiChatModel()
    return _gemini_instance


if __name__ == "__main__":
    # 测试代码
    print("测试 GeminiChatModel...")
    
    try:
        model = GeminiChatModel()
        
        if model.is_available():
            # 测试纯文本对话
            response = model.chat("你好，请简单介绍一下LDO稳压器的工作原理。")
            print("\n回复:")
            print(response)
        else:
            print("模型不可用")
            
    except Exception as e:
        print(f"测试失败: {e}")
