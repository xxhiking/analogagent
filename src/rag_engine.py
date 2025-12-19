"""
RAG Engine with Multimodal Support
Consolidates vector storage, multimodal indexing, and content linking.
"""
import os
import re
import hashlib
import json
from typing import List, Dict, Optional, Tuple
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

from pdf_processor import PDFProcessor

# Try to import CrossEncoder for reranking (optional)
try:
    from sentence_transformers import CrossEncoder
    RERANKER_AVAILABLE = True
except ImportError:
    RERANKER_AVAILABLE = False
    print("[RAGEngine] sentence-transformers not available, reranking disabled")
    print("  Install with: pip install sentence-transformers")

# Load environment variables
load_dotenv()


class RAGEngine:
    """
    Unified RAG engine that handles:
    1. PDF processing (formulas + figures)
    2. Text chunking and vector storage
    3. Multimodal indexing (linking text to formulas/figures)
    4. Retrieval with rich context (LaTeX formulas + figure paths)
    """
    
    def __init__(self, 
                 chroma_dir: str = "../chroma_db",
                 collection_name: str = "analog_circuit_knowledge",
                 index_path: str = "../chroma_db/multimodal_index.json"):
        """
        Initialize the RAG engine.
        
        Args:
            chroma_dir: Directory for ChromaDB storage
            collection_name: Name of the ChromaDB collection
            index_path: Path to save the multimodal index
        """
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name
        self.index_path = index_path
        
        # Create directories
        os.makedirs(chroma_dir, exist_ok=True)
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Initialize PDF processor
        self.pdf_processor = PDFProcessor(
            figures_dir=os.path.join(chroma_dir, "figures"),
            formulas_dir=os.path.join(chroma_dir, "formulas")
        )
        
        # Initialize embeddings
        self.embeddings = DashScopeEmbeddings(
            model="text-embedding-v4",
            dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
        )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Initialize multimodal index
        self.index = {
            'figures': {},  # figure_id -> metadata
            'formulas': {},  # formula_id -> metadata
            'text_to_figures': {},  # chunk_id -> [figure_ids]
            'text_to_formulas': {},  # chunk_id -> [formula_ids]
            'chunk_metadata': {}  # chunk_id -> {page, source}
        }
        self._load_index()
        
        # Initialize vector store (load if exists)
        self.vectorstore = None
        self._load_vectorstore()
        
        # Initialize reranker (optional)
        self.reranker = None
        self._init_reranker()
        
        print(f"[RAGEngine] Initialized")
        print(f"  - ChromaDB: {chroma_dir}")
        print(f"  - Collection: {collection_name}")
        print(f"  - Figures: {len(self.index['figures'])}")
        print(f"  - Formulas: {len(self.index['formulas'])}")
        print(f"  - Reranker: {'Enabled' if self.reranker else 'Disabled'}")
    
    def _load_index(self):
        """Load multimodal index from disk."""
        if os.path.exists(self.index_path):
            try:
                with open(self.index_path, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                    self.index.update(loaded)
                print(f"[RAGEngine] Loaded index: {self.index_path}")
            except Exception as e:
                print(f"[RAGEngine] Failed to load index: {e}")
    
    def _save_index(self):
        """Save multimodal index to disk."""
        try:
            with open(self.index_path, 'w', encoding='utf-8') as f:
                json.dump(self.index, f, ensure_ascii=False, indent=2)
            print(f"[RAGEngine] Saved index: {self.index_path}")
        except Exception as e:
            print(f"[RAGEngine] Failed to save index: {e}")
    
    def _load_vectorstore(self):
        """Load existing ChromaDB vector store."""
        try:
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.chroma_dir
            )
            print(f"[RAGEngine] Loaded vector store")
        except Exception as e:
            print(f"[RAGEngine] Vector store not found or error: {e}")
            self.vectorstore = None
    
    def _init_reranker(self):
        """
        Initialize the cross-encoder reranker model (optional).
        Uses a lightweight model for fast reranking.
        """
        if not RERANKER_AVAILABLE:
            print(f"[RAGEngine] Reranker initialization skipped (library not available)")
            return
        
        try:
            print(f"[RAGEngine] Loading reranker model...")
            # Use a lightweight, efficient reranker
            # Options:
            # - 'cross-encoder/ms-marco-MiniLM-L-6-v2' (fast, 80MB)
            # - 'BAAI/bge-reranker-base' (better accuracy, 280MB)
            # - 'BAAI/bge-reranker-large' (best accuracy, 560MB)
            model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
            
            self.reranker = CrossEncoder(model_name, max_length=512)
            print(f"[RAGEngine] ✓ Reranker loaded: {model_name}")
            
        except Exception as e:
            print(f"[RAGEngine] ⚠ Reranker initialization failed: {e}")
            print(f"  Continuing without reranking...")
            self.reranker = None
    
    def ingest(self, folder_path: str, force_rebuild: bool = False):
        """
        Ingest documents from a folder.
        
        Args:
            folder_path: Path to folder containing PDFs
            force_rebuild: If True, rebuild from scratch
        """
        print("\n" + "="*60)
        print(f"INGESTING DOCUMENTS FROM: {folder_path}")
        print("="*60)
        
        if force_rebuild:
            print("[RAGEngine] Force rebuild: clearing existing data")
            self.index = {
                'figures': {},
                'formulas': {},
                'text_to_figures': {},
                'text_to_formulas': {},
                'chunk_metadata': {}
            }
        
        # Find all PDFs
        pdf_files = []
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith('.pdf'):
                    pdf_files.append(os.path.join(root, file))
        
        if not pdf_files:
            print("[RAGEngine] No PDF files found!")
            return False
        
        print(f"[RAGEngine] Found {len(pdf_files)} PDF files")
        
        all_documents = []
        all_multimodal_items = []
        
        # Process each PDF
        for pdf_path in pdf_files:
            print(f"\n📄 Processing: {os.path.basename(pdf_path)}")
            
            # 1. Extract multimodal content (formulas + figures)
            items = self.pdf_processor.extract_content(pdf_path)
            all_multimodal_items.extend(items)
            
            # Store in index
            for item in items:
                if item['type'] == 'formula':
                    self.index['formulas'][item['id']] = item
                elif item['type'] == 'figure':
                    self.index['figures'][item['id']] = item
            
            # 2. Load and chunk text
            try:
                loader = PyPDFLoader(pdf_path)
                pages = loader.load()
                chunks = self.text_splitter.split_documents(pages)
                
                # Store chunk metadata
                for chunk in chunks:
                    chunk_id = self._get_chunk_id(chunk)
                    self.index['chunk_metadata'][chunk_id] = {
                        'page': chunk.metadata.get('page', -1),
                        'source': os.path.basename(pdf_path)
                    }
                
                all_documents.extend(chunks)
                print(f"  ✓ Extracted {len(chunks)} text chunks")
                
            except Exception as e:
                print(f"  ✗ Failed to process text: {e}")
        
        if not all_documents:
            print("[RAGEngine] No documents to ingest!")
            return False
        
        # 3. Build/update vector store
        print(f"\n💾 Building vector store with {len(all_documents)} chunks...")
        
        if force_rebuild or not self.vectorstore:
            self.vectorstore = Chroma.from_documents(
                documents=all_documents,
                embedding=self.embeddings,
                collection_name=self.collection_name,
                persist_directory=self.chroma_dir
            )
        else:
            # Add to existing
            self.vectorstore.add_documents(all_documents)
        
        print("  ✓ Vector store updated")
        
        # 4. Link content with advanced linking strategies
        print(f"\n🔗 Linking text chunks to formulas and figures (Advanced)...")
        links_created = self._advanced_link_content(all_documents, all_multimodal_items)
        print(f"  ✓ Created {links_created} links")
        
        # 5. Save index
        self._save_index()
        
        print("\n" + "="*60)
        print("INGESTION COMPLETE!")
        print(f"  - Text chunks: {len(all_documents)}")
        print(f"  - Formulas: {len(self.index['formulas'])}")
        print(f"  - Figures: {len(self.index['figures'])}")
        print(f"  - Links: {links_created}")
        print("="*60 + "\n")
        
        return True
    
    def _get_chunk_id(self, chunk: Document) -> str:
        """Generate a unique ID for a text chunk."""
        content = chunk.page_content
        source = chunk.metadata.get('source', 'unknown')
        page = chunk.metadata.get('page', -1)
        
        # Create hash from content + metadata
        hash_input = f"{source}|{page}|{content[:100]}"
        return hashlib.md5(hash_input.encode()).hexdigest()
    
    def _extract_figure_references(self, text: str) -> List[str]:
        """
        Extract figure references from text.
        
        Examples: "Figure 1.1", "Fig. 1-1", "图1.1", "图 1-1"
        
        Args:
            text: Text content to search
            
        Returns:
            List of figure references found
        """
        refs = []
        
        # Chinese captions: 图1.1, 图 1-1, 图1.1.1
        pattern_cn = r'图\s*[\d\.\-]+'
        refs.extend(re.findall(pattern_cn, text))
        
        # English captions: Figure 1.1, Fig. 1-1, Fig 1.1
        pattern_en = r'(?:Figure|Fig\.?)\s*[\d\.\-]+'
        refs.extend(re.findall(pattern_en, text, re.IGNORECASE))
        
        return refs
    
    def _match_figure_reference(self, refs: List[str], caption: str) -> bool:
        """
        Check if any reference matches the figure caption.
        
        Args:
            refs: List of references (e.g., ["Figure 1.1", "图2.3"])
            caption: Figure caption text
            
        Returns:
            True if match found
        """
        if not refs or not caption:
            return False
        
        for ref in refs:
            # Extract number parts from reference
            ref_numbers = re.findall(r'[\d\.\-]+', ref)
            
            for num in ref_numbers:
                # Check if caption contains the same number
                if num in caption:
                    return True
        
        return False
    
    def _advanced_link_content(self, documents: List[Document], 
                               multimodal_items: List[Dict]) -> int:
        """
        Link text chunks to formulas and figures using advanced strategies.
        
        Priority Logic:
        1. Explicit Reference (High): Text mentions "Figure X" matching caption
        2. Caption Match (Medium): Figure caption appears in text
        3. Formula Context (Medium): Formula LaTeX/equation number appears in text
        4. Page Proximity (Fallback): Same page linking
        
        Args:
            documents: List of text chunks
            multimodal_items: List of formulas and figures
            
        Returns:
            Number of links created
        """
        links_created = 0
        
        # Organize multimodal items by page and source for fallback
        items_by_page = {}
        for item in multimodal_items:
            source = os.path.basename(item['source'])
            page = item['page']
            key = f"{source}|{page}"
            
            if key not in items_by_page:
                items_by_page[key] = {'formulas': [], 'figures': []}
            
            if item['type'] == 'formula':
                items_by_page[key]['formulas'].append(item)
            elif item['type'] == 'figure':
                items_by_page[key]['figures'].append(item)
        
        # Separate figures and formulas for easier processing
        all_figures = [item for item in multimodal_items if item['type'] == 'figure']
        all_formulas = [item for item in multimodal_items if item['type'] == 'formula']
        
        # Process each text chunk
        for chunk in documents:
            chunk_id = self._get_chunk_id(chunk)
            content = chunk.page_content
            source = os.path.basename(chunk.metadata.get('source', ''))
            page = chunk.metadata.get('page', -1)
            page_key = f"{source}|{page}"
            
            # === FIGURE LINKING ===
            
            # Extract figure references from text
            fig_refs = self._extract_figure_references(content)
            
            # Strategy 1: Explicit Reference (High Priority)
            for fig in all_figures:
                # Skip if different source
                if os.path.basename(fig['source']) != source:
                    continue
                
                caption = fig.get('caption', '')
                
                # 1a. Reference matches caption
                if fig_refs and self._match_figure_reference(fig_refs, caption):
                    if chunk_id not in self.index['text_to_figures']:
                        self.index['text_to_figures'][chunk_id] = []
                    if fig['id'] not in self.index['text_to_figures'][chunk_id]:
                        self.index['text_to_figures'][chunk_id].append(fig['id'])
                        links_created += 1
                        print(f"  [Explicit Ref] Linked {fig['id']} to chunk (ref match)")
                    continue
                
                # Strategy 2: Caption Match (Medium Priority)
                # Caption appears verbatim in text
                if caption and len(caption) > 5 and caption in content:
                    if chunk_id not in self.index['text_to_figures']:
                        self.index['text_to_figures'][chunk_id] = []
                    if fig['id'] not in self.index['text_to_figures'][chunk_id]:
                        self.index['text_to_figures'][chunk_id].append(fig['id'])
                        links_created += 1
                        print(f"  [Caption Match] Linked {fig['id']} to chunk")
                    continue
                
                # Strategy 3: Contextual Keywords (Low Priority)
                # Short text with "as shown" keywords + same page
                if len(content) < 150 and fig['page'] == page:
                    if any(kw in content for kw in ['如图', '见图', '如下图', '上图', '下图',
                                                      'shown in', 'see Fig', 'as shown', 
                                                      'illustrated', 'depicted']):
                        if chunk_id not in self.index['text_to_figures']:
                            self.index['text_to_figures'][chunk_id] = []
                        if fig['id'] not in self.index['text_to_figures'][chunk_id]:
                            self.index['text_to_figures'][chunk_id].append(fig['id'])
                            links_created += 1
                            print(f"  [Context Keyword] Linked {fig['id']} to chunk")
                        continue
            
            # === FORMULA LINKING ===
            
            for formula in all_formulas:
                # Skip if different source
                if os.path.basename(formula['source']) != source:
                    continue
                
                latex = formula.get('latex', '')
                eq_num = formula.get('equation_number', '')
                
                # Strategy 1: Equation Number Match (High Priority)
                # Text mentions the equation number like "(3.1)"
                if eq_num and f"({eq_num})" in content:
                    if chunk_id not in self.index['text_to_formulas']:
                        self.index['text_to_formulas'][chunk_id] = []
                    if formula['id'] not in self.index['text_to_formulas'][chunk_id]:
                        self.index['text_to_formulas'][chunk_id].append(formula['id'])
                        links_created += 1
                        print(f"  [Eq Number] Linked {formula['id']} to chunk (eq {eq_num})")
                    continue
                
                # Strategy 2: LaTeX Match (Medium Priority)
                # Part of the LaTeX formula appears in text (at least 10 chars)
                if latex and len(latex) > 10:
                    # Extract key parts (without formatting)
                    latex_clean = latex.replace('\\', '').replace('{', '').replace('}', '')
                    # Check if significant part of formula appears in text
                    if len(latex_clean) > 15 and latex_clean[:15] in content:
                        if chunk_id not in self.index['text_to_formulas']:
                            self.index['text_to_formulas'][chunk_id] = []
                        if formula['id'] not in self.index['text_to_formulas'][chunk_id]:
                            self.index['text_to_formulas'][chunk_id].append(formula['id'])
                            links_created += 1
                            print(f"  [LaTeX Match] Linked {formula['id']} to chunk")
                        continue
                
                # Strategy 3: Formula Keywords + Same Page (Low Priority)
                if formula['page'] == page and len(content) < 200:
                    if any(kw in content for kw in ['公式', '方程', '表达式', 'equation', 
                                                      'formula', 'expression']):
                        # Check for math symbols
                        if any(sym in content for sym in ['=', '∫', '∑', '∂', '√']):
                            if chunk_id not in self.index['text_to_formulas']:
                                self.index['text_to_formulas'][chunk_id] = []
                            if formula['id'] not in self.index['text_to_formulas'][chunk_id]:
                                self.index['text_to_formulas'][chunk_id].append(formula['id'])
                                links_created += 1
                                print(f"  [Context Keyword] Linked {formula['id']} to chunk")
                            continue
            
            # === FALLBACK: PAGE PROXIMITY (for items not yet linked) ===
            
            if page_key in items_by_page:
                # Link remaining formulas on same page (conservative)
                for formula in items_by_page[page_key]['formulas']:
                    if chunk_id not in self.index['text_to_formulas']:
                        self.index['text_to_formulas'][chunk_id] = []
                    if formula['id'] not in self.index['text_to_formulas'][chunk_id]:
                        # Only add if not too many formulas already linked (avoid noise)
                        if len(self.index['text_to_formulas'][chunk_id]) < 3:
                            self.index['text_to_formulas'][chunk_id].append(formula['id'])
                            links_created += 1
                            print(f"  [Page Fallback] Linked {formula['id']} to chunk")
                
                # Link remaining figures on same page (conservative)
                for figure in items_by_page[page_key]['figures']:
                    if chunk_id not in self.index['text_to_figures']:
                        self.index['text_to_figures'][chunk_id] = []
                    if figure['id'] not in self.index['text_to_figures'][chunk_id]:
                        # Only add if not too many figures already linked
                        if len(self.index['text_to_figures'][chunk_id]) < 2:
                            self.index['text_to_figures'][chunk_id].append(figure['id'])
                            links_created += 1
                            print(f"  [Page Fallback] Linked {figure['id']} to chunk")
        
        return links_created
    
    def retrieve(self, query: str, k: int = 4, use_reranker: bool = True) -> str:
        """
        Retrieve context for a query with rich multimodal information.
        
        Args:
            query: Query string
            k: Number of chunks to retrieve (final count)
            use_reranker: Whether to apply reranking (if available)
            
        Returns:
            Rich text context with embedded LaTeX formulas and figure references
        """
        if not self.vectorstore:
            print("[RAGEngine] Vector store not initialized!")
            return ""
        
        print(f"\n[RAGEngine] Retrieving context for: {query}")
        
        # 1. Retrieve text chunks (fetch more if reranker available)
        try:
            # If reranker is available, fetch 3x more candidates for reranking
            fetch_k = k * 3 if (self.reranker and use_reranker) else k
            
            docs = self.vectorstore.similarity_search(query, k=fetch_k)
            print(f"[RAGEngine] Retrieved {len(docs)} initial candidates")
            
        except Exception as e:
            print(f"[RAGEngine] Retrieval error: {e}")
            return ""
        
        if not docs:
            return ""
        
        # 2. Apply reranking (if enabled and available)
        if self.reranker and use_reranker and len(docs) > k:
            print(f"[RAGEngine] Reranking {len(docs)} candidates...")
            
            try:
                # Prepare pairs for reranking
                pairs = [[query, doc.page_content] for doc in docs]
                
                # Score all pairs
                scores = self.reranker.predict(pairs)
                
                # Sort by score (descending) and keep top k
                doc_score_pairs = list(zip(docs, scores))
                doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
                
                # Keep top k
                docs = [doc for doc, score in doc_score_pairs[:k]]
                top_scores = [score for doc, score in doc_score_pairs[:k]]
                
                print(f"[RAGEngine] ✓ Reranking applied: reduced {len(pairs)} → {len(docs)} chunks")
                print(f"[RAGEngine] Top scores: {[f'{s:.4f}' for s in top_scores[:3]]}")
                
            except Exception as e:
                print(f"[RAGEngine] ⚠ Reranking failed: {e}")
                print(f"[RAGEngine] Falling back to original results (top {k})")
                docs = docs[:k]
        else:
            # No reranking, just limit to k
            docs = docs[:k]
            if self.reranker:
                print(f"[RAGEngine] Reranker available but not used (use_reranker=False or k sufficient)")
        
        print(f"[RAGEngine] Final result: {len(docs)} chunks")
        
        # 3. Build rich context
        context_parts = []
        
        for i, doc in enumerate(docs, 1):
            chunk_id = self._get_chunk_id(doc)
            
            # Add text content
            context_parts.append(f"--- Document Chunk {i} ---")
            context_parts.append(doc.page_content)
            
            # Add linked formulas (with LaTeX)
            formula_ids = self.index['text_to_formulas'].get(chunk_id, [])
            if formula_ids:
                context_parts.append("\n📐 Related Formulas:")
                for formula_id in formula_ids:
                    formula = self.index['formulas'].get(formula_id)
                    if formula:
                        eq_num = formula.get('equation_number', 'N/A')
                        latex = formula.get('latex', '')
                        context_parts.append(f"  Equation ({eq_num}): ${latex}$")
                        print(f"  ✓ Linked formula ({eq_num}): {latex[:50]}...")
            
            # Add linked figures
            figure_ids = self.index['text_to_figures'].get(chunk_id, [])
            if figure_ids:
                context_parts.append("\n🖼️ Related Figures:")
                for figure_id in figure_ids:
                    figure = self.index['figures'].get(figure_id)
                    if figure:
                        caption = figure.get('caption', 'No caption')
                        image_path = figure.get('image_path', '')
                        context_parts.append(f"  Figure: {caption}")
                        context_parts.append(f"  [Image: {image_path}]")
                        print(f"  ✓ Linked figure: {caption[:50]}...")
            
            context_parts.append("")  # Blank line between chunks
        
        rich_context = "\n".join(context_parts)
        
        print(f"[RAGEngine] Generated rich context ({len(rich_context)} chars)")
        
        return rich_context


# Singleton instance
_rag_engine_instance = None

def get_rag_engine() -> RAGEngine:
    """Get or create the singleton RAG engine instance."""
    global _rag_engine_instance
    if _rag_engine_instance is None:
        _rag_engine_instance = RAGEngine()
    return _rag_engine_instance
