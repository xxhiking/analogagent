"""
Main entry point for the Analog Circuit Design Agent.
Provides an interactive wizard CLI with session loop and HITL capabilities.
"""

import os
import sys
import uuid
from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig

from graph import build_graph
from rag import ingest_documents
from state import AgentState
from logger import setup_logging

# Load environment variables
load_dotenv()

# Initialize logging directories at startup
setup_logging()


def print_banner():
    """Print welcome banner."""
    print("\n" + "="*70)
    print("⚡ ANALOG CIRCUIT DESIGN AGENT ⚡")
    print("Production-Grade SPICE Netlist Generator with Active RAG")
    print("="*70 + "\n")


def wizard_setup():
    """
    Interactive wizard for initial setup.
    Returns: (should_ingest, ingest_path, execution_mode, user_query)
    """
    print("🧙 Setup Wizard\n")
    
    # Step 1: Data ingestion check (FIRST)
    print("📚 Step 1: Data Ingestion")
    print("Do you want to ingest new design documents?")
    print("  [y] Yes, ingest from a folder")
    print("  [n] No, use existing knowledge base")
    
    should_ingest = input("\nYour choice (y/n): ").strip().lower() == 'y'
    ingest_path = None
    
    if should_ingest:
        default_path = "../documents"  # Relative to src/
        ingest_path = input(f"\nEnter folder path (default: {default_path}): ").strip()
        if not ingest_path:
            ingest_path = default_path
        print(f"✅ Will ingest from: {ingest_path}\n")
    else:
        print("✅ Using existing knowledge base\n")
    
    # Step 2: Mode selection (SECOND)
    print("📋 Step 2: Execution Mode")
    print("Select Execution Mode:")
    print("  [1] Auto Mode (runs without pausing)")
    print("  [2] Interactive Mode (pause after each step for review)")
    
    while True:
        mode_choice = input("\nYour choice (1 or 2): ").strip()
        if mode_choice == "1":
            execution_mode = "auto"
            break
        elif mode_choice == "2":
            execution_mode = "interactive"
            break
        else:
            print("❌ Invalid choice. Please enter 1 or 2.")
    
    print(f"✅ Selected: {execution_mode.upper()} mode\n")
    
    # Step 3: Query input (THIRD)
    print("📝 Step 3: Circuit Design Request")
    print("Enter Your Circuit Design Request:")
    user_query = input("> ").strip()
    
    while not user_query:
        print("❌ Query cannot be empty. Please try again.")
        user_query = input("> ").strip()
    
    print(f"✅ Query received: {user_query}\n")
    
    return should_ingest, ingest_path, execution_mode, user_query


def handle_interrupt(app, config, state):
    """
    Handle interrupts in interactive mode.
    Returns: (should_continue, updated_state)
    """
    print("\n" + "⏸"*30)
    print("⏸️  PAUSED (Interactive Mode)")
    print("⏸"*30)
    
    # Show current state
    print("\n📊 Current State:")
    if state.get("analysis_reasoning"):
        # Print FULL reasoning without truncation
        print(f"\n  🧠 Analysis Reasoning:")
        print("  " + "-"*58)
        print(f"  {state['analysis_reasoning']}")
        print("  " + "-"*58)
    if state.get("search_queries"):
        print(f"\n  🔍 Search Queries: {state['search_queries']}")
    if state.get("retrieved_context"):
        # Print FULL retrieved context without truncation
        print(f"\n  📚 Retrieved Context:")
        print("  " + "-"*58)
        print(f"  {state['retrieved_context']}")
        print("  " + "-"*58)
    if state.get("netlist_code"):
        print(f"\n  ⚡ Netlist Generated: Yes ({len(state['netlist_code'])} chars)")
    
    print("\n🤔 What would you like to do?")
    print("  [c] Continue to next step")
    print("  [r] Retry this step with feedback")
    
    while True:
        decision = input("\nYour choice (c/r): ").strip().lower()
        if decision in ['c', 'r']:
            break
        print("❌ Invalid choice. Please enter 'c' or 'r'.")
    
    if decision == 'r':
        feedback = input("\n💬 Enter your feedback/instructions: ").strip()
        state["human_decision"] = "retry"
        state["human_feedback"] = feedback
        print(f"✅ Will retry with: {feedback}")
    else:
        state["human_decision"] = "continue"
        state["human_feedback"] = ""
        print("✅ Continuing to next step...")
    
    # Update the state and continue
    app.update_state(config, state)
    return decision == 'c', state


def run_agent_session(app, initial_state, thread_id):
    """
    Run a single agent session with the given state and thread ID.
    Handles the Run -> Pause -> Resume loop for interactive mode.
    Returns: final_state
    """
    config = RunnableConfig(configurable={"thread_id": thread_id})
    is_interactive = initial_state["execution_mode"] == "interactive"
    
    print(f"\n🚀 Starting agent (Thread ID: {thread_id})...\n")
    
    final_state = initial_state
    current_input = initial_state
    
    # Main execution loop: handles interrupts and resumes
    while True:
        # Stream the graph execution (or resume if current_input is None)
        for event in app.stream(current_input, config, stream_mode="values"):
            final_state = event
        
        # After stream exhausts, check if we're at an interrupt point
        graph_state = app.get_state(config)
        
        if not graph_state.next:
            # Graph is completely finished (no more nodes to execute)
            break
        
        # We're paused at an interrupt point (interactive mode)
        if is_interactive:
            should_continue, final_state = handle_interrupt(app, config, final_state)
            
            # CRUCIAL: Set current_input to None to resume from current state
            # This tells LangGraph: "continue from where you left off"
            current_input = None
            
            # Continue the while loop, which will call app.stream(None, config)
            # to resume execution from the interrupted node
        else:
            # Should not happen in auto mode, but break to be safe
            break
    
    return final_state


def post_task_menu():
    """
    Show menu after task completion.
    Returns: choice (1, 2, or 3)
    """
    print("\n" + "🎯"*30)
    print("✅ Task Completed!")
    print("🎯"*30)
    
    print("\n📋 What's next?")
    print("  [1] Refine/Retry - Improve the current result (keeps context)")
    print("  [2] New Task - Start a fresh circuit design (clears context)")
    print("  [3] Exit")
    
    while True:
        choice = input("\nYour choice (1/2/3): ").strip()
        if choice in ['1', '2', '3']:
            return choice
        print("❌ Invalid choice. Please enter 1, 2, or 3.")


def main():
    """Main entry point."""
    print_banner()
    
    # Check if command-line arguments are provided
    if len(sys.argv) > 1:
        print("⚠️  Command-line arguments detected. Using wizard mode instead.")
        print("   (This agent uses an interactive wizard for better UX)\n")
    
    # Run wizard setup (returns: should_ingest, ingest_path, execution_mode, user_query)
    should_ingest, ingest_path, execution_mode, user_query = wizard_setup()
    
    # Handle document ingestion FIRST (before building graph or initializing state)
    if should_ingest and ingest_path:
        if os.path.exists(ingest_path):
            ingest_documents(ingest_path)
        else:
            print(f"⚠️  Path not found: {ingest_path}")
            print("   Continuing without ingestion...\n")
    
    # Build graph AFTER ingestion
    is_interactive = (execution_mode == "interactive")
    app = build_graph(is_interactive=is_interactive)
    
    # Initialize state
    current_state = AgentState(
        user_query=user_query,
        execution_mode=execution_mode,
        analysis_reasoning="",
        needs_rag=False,
        search_queries=[],
        retrieved_context="",
        netlist_code="",
        human_decision="",
        human_feedback=""
    )
    
    # Generate initial thread ID
    thread_id = str(uuid.uuid4())
    
    # Session loop
    while True:
        # Run the agent
        final_state = run_agent_session(app, current_state, thread_id)
        
        # Show final result
        if final_state.get("netlist_code"):
            print("\n" + "="*70)
            print("🎉 FINAL SPICE NETLIST")
            print("="*70)
            print(final_state["netlist_code"])
            print("="*70)
        
        # Post-task menu
        choice = post_task_menu()
        
        if choice == '1':
            # Refine/Retry - Keep thread_id (maintain memory)
            print("\n🔄 Refining current design...\n")
            feedback = input("💬 Enter your refinement instructions: ").strip()
            
            current_state = AgentState(
                user_query=feedback,  # Use feedback as new query
                execution_mode=execution_mode,
                analysis_reasoning="",
                needs_rag=False,
                search_queries=[],
                retrieved_context="",
                netlist_code="",
                human_decision="",
                human_feedback=""
            )
            # Keep the same thread_id to maintain context
            
        elif choice == '2':
            # New Task - Generate new thread_id (clear memory)
            print("\n🆕 Starting new circuit design...\n")
            new_query = input("📝 Enter your new circuit design request: ").strip()
            
            while not new_query:
                print("❌ Query cannot be empty. Please try again.")
                new_query = input("> ").strip()
            
            current_state = AgentState(
                user_query=new_query,
                execution_mode=execution_mode,
                analysis_reasoning="",
                needs_rag=False,
                search_queries=[],
                retrieved_context="",
                netlist_code="",
                human_decision="",
                human_feedback=""
            )
            # Generate new thread_id to clear context
            thread_id = str(uuid.uuid4())
            
        else:  # choice == '3'
            print("\n👋 Thank you for using Analog Circuit Design Agent!")
            print("   Goodbye! ⚡\n")
            break


if __name__ == "__main__":
    main()
