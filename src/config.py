"""
Configuration management for the Analog Circuit Design Agent.
Centralizes all paths and settings for easy maintenance.
"""

import os
from dotenv import load_dotenv


class Config:
    """
    Centralized configuration for the analog circuit agent.
    Manages all paths, model settings, and ensures directories are created automatically.
    """
    
    _instance = None
    
    def __new__(cls):
        """Singleton pattern to ensure single config instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        
        # 加载环境变量
        load_dotenv()
        
        # 初始化路径和模型配置
        self._init_paths()
        self._init_models()
    
    def _init_paths(self):
        """Initialize all path configurations."""
        # 项目根目录 (src 的父目录)
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # === 数据库路径配置 ===
        self.data_base_root = os.path.join(self.project_root, "data_base")
        self.chroma_db_path = os.path.join(self.data_base_root, "chroma_db")
        self.figures_dir = os.path.join(self.data_base_root, "figures")
        self.formulas_dir = os.path.join(self.data_base_root, "formulas")
        self.index_path = os.path.join(self.data_base_root, "multimodal_index.json")
        
        # === Workspace 输出路径配置 ===
        self.workspace_root = os.path.join(self.project_root, "workspace")
        self.topology_dir = os.path.join(self.workspace_root, "topologies")
        self.netlist_dir = os.path.join(self.workspace_root, "netlists")
        self.report_dir = os.path.join(self.workspace_root, "reports")
        self.simulation_dir = os.path.join(self.workspace_root, "simulations")
        self.logs_dir = os.path.join(self.workspace_root, "logs")
        
        # === 文档目录 ===
        self.documents_dir = os.path.join(self.project_root, "documents")
        
        # 自动创建所有必要的目录
        self._create_directories()
    
    def _init_models(self):
        """Initialize model configurations from environment variables."""
        # === LLM 配置 (Qwen via DashScope) ===
        self.dashscope_api_key = os.getenv("DASHSCOPE_API_KEY", "")
        self.llm_base_url = os.getenv(
            "LLM_BASE_URL", 
            "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        self.llm_model_name = os.getenv("LLM_MODEL", "qwen3-32b")
        self.llm_temperature = float(os.getenv("LLM_TEMPERATURE", "0"))
        self.llm_streaming = os.getenv("LLM_STREAMING", "true").lower() == "true"
        self.llm_enable_thinking = os.getenv("LLM_ENABLE_THINKING", "false").lower() == "true"
        
        # === Embedding 配置 ===
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
        
        # === Gemini 配置 (Vision) ===
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "")
        self.gemini_model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    
    def _create_directories(self):
        """Create all required directories if they don't exist."""
        directories = [
            self.data_base_root,
            self.chroma_db_path,
            self.figures_dir,
            self.formulas_dir,
            self.workspace_root,
            self.topology_dir,
            self.netlist_dir,
            self.report_dir,
            self.simulation_dir,
            self.logs_dir,
        ]
        for path in directories:
            os.makedirs(path, exist_ok=True)
    
    def get_topology_path(self, task_id: str) -> str:
        """Get the path for saving topology JSON."""
        return os.path.join(self.topology_dir, f"{task_id}_topology.json")
    
    def get_netlist_path(self, task_id: str) -> str:
        """Get the path for saving SPICE netlist."""
        return os.path.join(self.netlist_dir, f"{task_id}.sp")
    
    def get_simulation_path(self, task_id: str, iteration: int) -> str:
        """Get the path for saving simulation netlist per iteration."""
        return os.path.join(self.simulation_dir, f"{task_id}_sim_iter{iteration}.sp")
    
    def get_report_path(self, task_id: str) -> str:
        """Get the path for saving design report."""
        return os.path.join(self.report_dir, f"{task_id}_report.md")
    
    def __repr__(self):
        return f"""Config(
    # Paths
    project_root={self.project_root},
    workspace_root={self.workspace_root},
    data_base_root={self.data_base_root},
    
    # LLM
    llm_model={self.llm_model_name},
    llm_temperature={self.llm_temperature},
    
    # Embedding
    embedding_model={self.embedding_model},
    
    # Gemini
    gemini_model={self.gemini_model_name}
)"""


# Global config instance
config = Config()


def get_config() -> Config:
    """Get the global config instance."""
    return config
