"""
Knowledge Base Ingestion Script
Run this to build/rebuild the multimodal RAG knowledge base
"""
import os
import sys
from pathlib import Path

def main():
    """Ingest documents into the RAG system."""
    print("\n" + "="*60)
    print("KNOWLEDGE BASE INGESTION")
    print("="*60)
    
    # Import RAG engine
    try:
        from rag_engine import get_rag_engine
    except ImportError as e:
        print(f"✗ Failed to import rag_engine: {e}")
        print("  Make sure you're in the correct directory")
        return
    
    # Configuration
    documents_folder = "../documents"  # Relative to src/
    force_rebuild = True  # Set to False for incremental updates
    
    # Check if documents folder exists
    if not os.path.exists(documents_folder):
        print(f"✗ Documents folder not found: {documents_folder}")
        print("\nCreating documents folder...")
        os.makedirs(documents_folder, exist_ok=True)
        print(f"✓ Created: {documents_folder}")
        print("\n📝 Please add PDF files to this folder and run again")
        return
    
    # Count PDFs
    pdf_files = list(Path(documents_folder).glob("**/*.pdf"))
    
    if not pdf_files:
        print(f"✗ No PDF files found in: {documents_folder}")
        print("\n📝 Please add PDF files and run again")
        return
    
    print(f"\n📚 Found {len(pdf_files)} PDF file(s):")
    for pdf in pdf_files[:10]:  # Show first 10
        print(f"  - {pdf.name}")
    if len(pdf_files) > 10:
        print(f"  ... and {len(pdf_files) - 10} more")
    
    # Ask for confirmation if rebuilding
    if force_rebuild:
        print(f"\n⚠ WARNING: force_rebuild=True will delete existing data")
        response = input("Continue? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("Aborted.")
            return
    
    # Get RAG engine
    print("\n" + "="*60)
    print("Initializing RAG Engine...")
    print("="*60)
    
    try:
        rag_engine = get_rag_engine()
    except Exception as e:
        print(f"✗ Failed to initialize RAG engine: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Start ingestion
    print("\n" + "="*60)
    print("Starting ingestion...")
    print("="*60)
    print("⏳ This may take several minutes depending on:")
    print("  - Number and size of PDFs")
    print("  - Whether Pix2Text is installed (formula OCR)")
    print("  - First-time model downloads\n")
    
    try:
        success = rag_engine.ingest(
            folder_path=documents_folder,
            force_rebuild=force_rebuild
        )
        
        if success:
            print("\n" + "="*60)
            print("✅ INGESTION COMPLETE!")
            print("="*60)
            print("\nKnowledge base statistics:")
            print(f"  - Total formulas: {len(rag_engine.index['formulas'])}")
            print(f"  - Total figures: {len(rag_engine.index['figures'])}")
            print(f"  - Total text chunks: ~{rag_engine.vectorstore._collection.count() if rag_engine.vectorstore else 0}")
            
            print("\n✅ You can now use the agent:")
            print("   python main.py")
            
        else:
            print("\n" + "="*60)
            print("✗ INGESTION FAILED")
            print("="*60)
            print("Check the error messages above")
            
    except KeyboardInterrupt:
        print("\n\n⚠ Ingestion interrupted by user")
        print("Partial data may have been saved")
        
    except Exception as e:
        print(f"\n✗ Ingestion failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
