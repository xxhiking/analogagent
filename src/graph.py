"""
LangGraph workflow definition.
Defines the state machine for the circuit design agent with simulation loop.

Features:
- Multimodal RAG retrieval
- Self-correction loop (generate -> simulate -> retry)
- Automatic report generation
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from state import AgentState
from nodes import (
    analyze_query_node, 
    retrieve_node, 
    generate_netlist_node, 
    simulate_node,
    generate_report_node  # New: 报告生成节点
)


def should_retrieve(state: AgentState) -> str:
    """Route after analysis: check if RAG is needed."""
    if state.get("human_decision") == "retry":
        return "analyze"
    
    if state.get("needs_rag", False):
        return "retrieve"
    else:
        return "generate"


def should_continue_after_retrieve(state: AgentState) -> str:
    """Route after retrieval: check for retry or continue."""
    if state.get("human_decision") == "retry":
        return "analyze"
    else:
        return "generate"


def should_retry_after_simulation(state: AgentState) -> str:
    """
    Route after simulation: check verification status and iteration count.
    
    Logic:
    - If verified: Go to report generation
    - If not verified AND iteration_count < 3: Retry (go back to generate)
    - If not verified AND iteration_count >= 3: Go to report generation anyway
    """
    is_verified = state.get("is_verified", False)
    iteration_count = state.get("iteration_count", 1)
    
    if is_verified:
        print(f"\n✅ Design verified! Generating report...")
        return "report"  # Go to report generation
    else:
        if iteration_count < 3:
            print(f"\n🔄 Design not verified. Retrying (iteration {iteration_count}/3)...")
            return "generate"  # Self-correction loop
        else:
            print(f"\n⚠️  Max iterations reached (3). Generating final report...")
            return "report"  # Generate report even if not fully verified


def build_graph(is_interactive: bool = False):
    """
    Build the LangGraph workflow with simulation loop and report generation.
    
    Args:
        is_interactive: If True, set interrupt_after for all nodes (HITL mode)
        
    Returns:
        Compiled graph ready for execution with checkpointer
    """
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("analyze", analyze_query_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_netlist_node)
    workflow.add_node("simulate", simulate_node)
    workflow.add_node("report", generate_report_node)  # New: 报告生成
    
    # Define edges
    workflow.set_entry_point("analyze")
    
    # Conditional routing after analysis
    workflow.add_conditional_edges(
        "analyze",
        should_retrieve,
        {
            "analyze": "analyze",  # Retry loops back
            "retrieve": "retrieve",
            "generate": "generate"
        }
    )
    
    # Conditional routing after retrieval
    workflow.add_conditional_edges(
        "retrieve",
        should_continue_after_retrieve,
        {
            "analyze": "analyze",  # Retry loops back
            "generate": "generate"
        }
    )
    
    # Generate now goes to simulate
    workflow.add_edge("generate", "simulate")
    
    # Conditional routing after simulation (includes report generation)
    workflow.add_conditional_edges(
        "simulate",
        should_retry_after_simulation,
        {
            "generate": "generate",  # Retry loop: simulate -> generate
            "report": "report"  # Success or max retries -> report
        }
    )
    
    # Report generation leads to END
    workflow.add_edge("report", END)
    
    # ALWAYS initialize memory for persistence
    memory = MemorySaver()
    
    # Determine interrupt points based on mode
    interrupt_points = ["analyze", "retrieve", "generate", "simulate", "report"] if is_interactive else []
    
    # ALWAYS compile with checkpointer
    return workflow.compile(
        checkpointer=memory,
        interrupt_after=interrupt_points
    )
