"""
State definition for the Analog Circuit Design Agent.
Defines the shared state structure that flows through the LangGraph.
"""

from typing import TypedDict, List, Dict, Any, Literal


class AgentState(TypedDict):
    """
    The state object that is passed between nodes in the graph.
    
    Fields:
        user_query: The original user request for circuit design
        execution_mode: "auto" (runs without pausing) or "interactive" (pauses at each node)
        analysis_reasoning: LLM's reasoning about the query
        needs_rag: Boolean indicating if RAG retrieval is needed
        search_queries: List of optimized search queries for vector retrieval (Query Expansion)
        retrieved_context: Combined context from RAG retrieval
        netlist_code: Generated SPICE netlist
        human_decision: User's decision at interrupt points ("continue" or "retry")
        human_feedback: User's feedback when retry is selected
        
        # Simulation & Verification fields
        simulation_results: Dict[str, Any]  # Stores UGF, PM, Gain, errors, etc.
        is_verified: bool  # True if simulation passed specs
        iteration_count: int  # Number of generate-simulate cycles (prevents infinite loops)
        
        # Multimodal RAG fields (新增)
        retrieved_images: List[str]  # 检索到的图片路径列表
        retrieved_formulas: List[str]  # 检索到的公式图片路径列表
        
        # Design Mode (新增: 小信号模型支持)
        design_mode: Literal["transistor", "small_signal"]  # 设计模式: transistor=晶体管级, small_signal=小信号模型
        
        # Report Generation (新增)
        report_path: str  # 生成的报告文件路径
    """
    user_query: str
    execution_mode: str
    analysis_reasoning: str
    needs_rag: bool
    search_queries: List[str]
    retrieved_context: str
    netlist_code: str
    human_decision: str
    human_feedback: str
    
    # Simulation & Verification
    simulation_results: Dict[str, Any]
    is_verified: bool
    iteration_count: int
    
    # Multimodal RAG (新增)
    retrieved_images: List[str]
    retrieved_formulas: List[str]
    
    # Design Mode (新增)
    design_mode: str  # "transistor" or "small_signal"
    
    # Report (新增)
    report_path: str
    
    # Task ID (新增: 用于统一文件命名)
    task_id: str  # 例如: "Miller_LDO_20251219_1030"
