"""
Test script for the Analog Circuit Design Agent.
Run this to verify installation and basic functionality.
"""

import os
import sys

def test_imports():
    """Test if all required packages can be imported."""
    print("Testing imports...")
    try:
        import langgraph
        print(f"  ✓ langgraph: {langgraph.__version__}")
    except ImportError as e:
        print(f"  ✗ langgraph: {e}")
        return False
    
    try:
        import langchain
        print(f"  ✓ langchain: {langchain.__version__}")
    except ImportError as e:
        print(f"  ✗ langchain: {e}")
        return False
    
    try:
        from langchain_core.prompts import ChatPromptTemplate
        print("  ✓ langchain_core")
    except ImportError as e:
        print(f"  ✗ langchain_core: {e}")
        return False
    
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        print("  ✓ langchain_text_splitters")
    except ImportError as e:
        print(f"  ✗ langchain_text_splitters: {e}")
        return False
    
    try:
        from langchain_openai import ChatOpenAI
        print("  ✓ langchain_openai")
    except ImportError as e:
        print(f"  ✗ langchain_openai: {e}")
        return False
    
    try:
        from langchain_community.vectorstores import Chroma
        print("  ✓ langchain_community")
    except ImportError as e:
        print(f"  ✗ langchain_community: {e}")
        return False
    
    try:
        import chromadb
        print(f"  ✓ chromadb: {chromadb.__version__}")
    except ImportError as e:
        print(f"  ✗ chromadb: {e}")
        return False
    
    try:
        import dashscope
        print(f"  ✓ dashscope: {dashscope.__version__}")
    except ImportError as e:
        print(f"  ✗ dashscope: {e}")
        return False
    
    try:
        from pydantic import BaseModel
        print("  ✓ pydantic")
    except ImportError as e:
        print(f"  ✗ pydantic: {e}")
        return False
    
    print("✅ All imports successful!\n")
    return True


def test_env():
    """Test if environment variables are set."""
    print("Testing environment variables...")
    
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if api_key and api_key != "sk-xxx":
        print(f"  ✓ DASHSCOPE_API_KEY is set (starts with: {api_key[:10]}...)")
        return True
    else:
        print("  ✗ DASHSCOPE_API_KEY not set or still using example value")
        print("    Please edit .env file and add your API key")
        return False


def test_module_structure():
    """Test if project modules can be imported."""
    print("\nTesting project structure...")
    
    try:
        from state import AgentState
        print("  ✓ state.py")
    except ImportError as e:
        print(f"  ✗ state.py: {e}")
        return False
    
    try:
        from rag import get_retriever, ingest_documents
        print("  ✓ rag.py")
    except ImportError as e:
        print(f"  ✗ rag.py: {e}")
        return False
    
    try:
        from nodes import analyze_query_node, retrieve_node, generate_netlist_node
        print("  ✓ nodes.py")
    except ImportError as e:
        print(f"  ✗ nodes.py: {e}")
        return False
    
    try:
        from graph import build_graph
        print("  ✓ graph.py")
    except ImportError as e:
        print(f"  ✗ graph.py: {e}")
        return False
    
    print("✅ All modules can be imported!\n")
    return True


def test_graph_creation():
    """Test if graph can be created."""
    print("Testing graph creation...")
    
    try:
        from graph import build_graph
        
        # Test auto mode
        app = build_graph(is_interactive=False)
        print("  ✓ Auto mode graph created")
        
        # Test interactive mode
        app_interactive = build_graph(is_interactive=True)
        print("  ✓ Interactive mode graph created")
        
        print("✅ Graph creation successful!\n")
        return True
    except Exception as e:
        print(f"  ✗ Graph creation failed: {e}")
        return False


def test_state_creation():
    """Test if state can be created."""
    print("Testing state creation...")
    
    try:
        from state import AgentState
        
        state = AgentState(
            user_query="Design a CMOS inverter",
            execution_mode="auto",
            analysis_reasoning="",
            needs_rag=False,
            search_queries=[],
            retrieved_context="",
            netlist_code="",
            human_decision="",
            human_feedback=""
        )
        
        print("  ✓ AgentState created successfully")
        print(f"    Query: {state['user_query']}")
        print(f"    Mode: {state['execution_mode']}")
        
        print("✅ State creation successful!\n")
        return True
    except Exception as e:
        print(f"  ✗ State creation failed: {e}")
        return False


def test_documents_folder():
    """Test if documents folder exists."""
    print("Testing documents folder...")
    
    if os.path.exists("../documents"):  # Relative to src/
        files = os.listdir("../documents")
        print(f"  ✓ documents/ folder exists")
        print(f"    Contains {len(files)} file(s)")
        if files:
            for f in files[:5]:  # Show first 5 files
                print(f"      - {f}")
        return True
    else:
        print("  ⚠ documents/ folder not found")
        print("    Create it with: mkdir documents")
        return False


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("🧪 ANALOG CIRCUIT DESIGN AGENT - INSTALLATION TEST")
    print("="*60 + "\n")
    
    results = []
    
    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("Environment", test_env()))
    results.append(("Module Structure", test_module_structure()))
    results.append(("State Creation", test_state_creation()))
    results.append(("Graph Creation", test_graph_creation()))
    results.append(("Documents Folder", test_documents_folder()))
    
    # Summary
    print("="*60)
    print("📊 TEST SUMMARY")
    print("="*60)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status}: {test_name}")
    
    total = len(results)
    passed = sum(1 for _, r in results if r)
    
    print(f"\n  Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! You're ready to use the agent.")
        print("   Run: python -m main")
    elif passed >= total - 1:
        print("\n⚠️  Almost ready! Check the failed test above.")
    else:
        print("\n❌ Some tests failed. Please fix the issues above.")
    
    print("\n" + "="*60 + "\n")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
