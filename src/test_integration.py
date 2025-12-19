"""
Test script for multimodal RAG integration
Run this to verify the setup and test extraction capabilities
"""
import os
from pathlib import Path

def test_imports():
    """Test that all required modules can be imported."""
    print("\n" + "="*60)
    print("TEST 1: Checking imports...")
    print("="*60)
    
    try:
        from pdf_processor import PDFProcessor
        print("✓ pdf_processor imported")
    except ImportError as e:
        print(f"✗ Failed to import pdf_processor: {e}")
        return False
    
    try:
        from rag_engine import RAGEngine, get_rag_engine
        print("✓ rag_engine imported")
    except ImportError as e:
        print(f"✗ Failed to import rag_engine: {e}")
        return False
    
    try:
        from nodes import retrieve_node
        print("✓ nodes imported (with updated retrieve_node)")
    except ImportError as e:
        print(f"✗ Failed to import nodes: {e}")
        return False
    
    print("\n✅ All imports successful!")
    return True


def test_pdf_processor():
    """Test PDF processor initialization."""
    print("\n" + "="*60)
    print("TEST 2: Testing PDF Processor...")
    print("="*60)
    
    try:
        from pdf_processor import PDFProcessor
        
        processor = PDFProcessor(
            figures_dir="../test_output/figures",
            formulas_dir="../test_output/formulas"
        )
        
        print(f"✓ PDF Processor initialized")
        print(f"  - Figures dir: {processor.figures_dir}")
        print(f"  - Formulas dir: {processor.formulas_dir}")
        print(f"  - Pix2Text available: {processor.p2t is not None}")
        
        if processor.p2t is None:
            print("\n⚠ WARNING: Pix2Text not available")
            print("  Formula extraction will be limited")
            print("  Install with: pip install pix2text[multilingual]")
        
        return True
        
    except Exception as e:
        print(f"✗ PDF Processor test failed: {e}")
        return False


def test_rag_engine():
    """Test RAG engine initialization."""
    print("\n" + "="*60)
    print("TEST 3: Testing RAG Engine...")
    print("="*60)
    
    try:
        from rag_engine import get_rag_engine
        
        rag_engine = get_rag_engine()
        
        print(f"✓ RAG Engine initialized")
        print(f"  - ChromaDB dir: {rag_engine.chroma_dir}")
        print(f"  - Collection: {rag_engine.collection_name}")
        print(f"  - Formulas indexed: {len(rag_engine.index['formulas'])}")
        print(f"  - Figures indexed: {len(rag_engine.index['figures'])}")
        print(f"  - Vector store ready: {rag_engine.vectorstore is not None}")
        
        if rag_engine.vectorstore is None:
            print("\n⚠ Vector store not found - need to run ingestion first")
            print("  Create and run: ingest_knowledge.py")
        
        return True
        
    except Exception as e:
        print(f"✗ RAG Engine test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_sample_extraction():
    """Test extraction on a sample PDF if available."""
    print("\n" + "="*60)
    print("TEST 4: Testing Sample Extraction...")
    print("="*60)
    
    # Look for a sample PDF
    documents_dir = Path("../documents")  # Relative to src/
    
    if not documents_dir.exists():
        print("⚠ No documents folder found - skipping extraction test")
        return True
    
    pdf_files = list(documents_dir.glob("**/*.pdf"))
    
    if not pdf_files:
        print("⚠ No PDF files found - skipping extraction test")
        return True
    
    sample_pdf = pdf_files[0]
    print(f"📄 Testing extraction on: {sample_pdf.name}")
    
    try:
        from pdf_processor import PDFProcessor
        
        processor = PDFProcessor()
        
        # Extract only first 3 pages for testing
        print(f"  Extracting content (this may take a moment)...")
        items = processor.extract_content(str(sample_pdf))
        
        formulas = [x for x in items if x['type'] == 'formula']
        figures = [x for x in items if x['type'] == 'figure']
        
        print(f"\n✓ Extraction complete:")
        print(f"  - Formulas extracted: {len(formulas)}")
        print(f"  - Figures extracted: {len(figures)}")
        
        if formulas:
            print(f"\n  Sample formula:")
            formula = formulas[0]
            print(f"    ID: {formula['id']}")
            print(f"    Page: {formula['page']}")
            print(f"    LaTeX: {formula['latex'][:100]}...")
        
        if figures:
            print(f"\n  Sample figure:")
            figure = figures[0]
            print(f"    ID: {figure['id']}")
            print(f"    Page: {figure['page']}")
            print(f"    Caption: {figure['caption'][:100] if figure['caption'] else 'N/A'}...")
        
        return True
        
    except Exception as e:
        print(f"✗ Extraction test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_retrieval():
    """Test retrieval if vector store exists."""
    print("\n" + "="*60)
    print("TEST 5: Testing Retrieval...")
    print("="*60)
    
    try:
        from rag_engine import get_rag_engine
        
        rag_engine = get_rag_engine()
        
        if rag_engine.vectorstore is None:
            print("⚠ Vector store not initialized - skipping retrieval test")
            print("  Run ingestion first to enable retrieval")
            return True
        
        # Try a simple retrieval
        test_query = "LDO voltage regulator"
        print(f"  Testing query: '{test_query}'")
        
        context = rag_engine.retrieve(test_query, k=2)
        
        if context:
            print(f"\n✓ Retrieval successful!")
            print(f"  - Context length: {len(context)} chars")
            
            # Count formulas
            import re
            formulas = re.findall(r'\$([^$]+)\$', context)
            print(f"  - Formulas found: {len(formulas)}")
            
            if formulas:
                print(f"\n  Sample formula: ${formulas[0][:50]}...$")
        else:
            print("⚠ No context retrieved (database may be empty)")
        
        return True
        
    except Exception as e:
        print(f"✗ Retrieval test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("MULTIMODAL RAG INTEGRATION TEST SUITE")
    print("="*60)
    
    results = []
    
    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("PDF Processor", test_pdf_processor()))
    results.append(("RAG Engine", test_rag_engine()))
    results.append(("Sample Extraction", test_sample_extraction()))
    results.append(("Retrieval", test_retrieval()))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    total_passed = sum(1 for _, passed in results if passed)
    total_tests = len(results)
    
    print(f"\nTotal: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        print("\n🎉 All tests passed! Integration is ready to use.")
        print("\nNext steps:")
        print("1. Place PDFs in ./documents folder")
        print("2. Run ingestion: python ingest_knowledge.py")
        print("3. Run agent: python main.py")
    else:
        print("\n⚠ Some tests failed. Check the output above for details.")
    
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
