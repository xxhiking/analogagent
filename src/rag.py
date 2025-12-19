"""
多模态 RAG 模块 (Multimodal RAG)
支持 PDF 文本、图片、公式的提取、索引和检索。

Features:
1. 多格式文档加载 (PDF, JSON, MD, TXT)
2. PDF 图片自动提取 (电路图、波形图等)
3. PDF 公式自动提取 (LaTeX OCR)
4. 文本-图片-公式关联索引
5. 多模态检索 (返回文本+图片路径+公式)
"""

import os
import re
from typing import List, Tuple, Dict, Optional
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    JSONLoader,
    UnstructuredMarkdownLoader
)
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

# Import multimodal extractors
from utils.figure_extractor import FigureExtractor
from utils.formula_extractor import FormulaExtractor
from utils.multimodal_index import MultimodalIndex

# Load environment variables
load_dotenv()

# Constants
DATA_BASE_ROOT = "../data_base"
CHROMA_DB_PATH = os.path.join(DATA_BASE_ROOT, "chroma_db")
COLLECTION_NAME = "analog_circuit_knowledge"
FIGURES_DIR = os.path.join(DATA_BASE_ROOT, "figures")
FORMULAS_DIR = os.path.join(DATA_BASE_ROOT, "formulas")
INDEX_PATH = os.path.join(DATA_BASE_ROOT, "multimodal_index.json")


class MultimodalRAG:
    """多模态 RAG 引擎"""
    
    def __init__(
        self,
        chroma_db_path: str = CHROMA_DB_PATH,
        collection_name: str = COLLECTION_NAME,
        figures_dir: str = FIGURES_DIR,
        formulas_dir: str = FORMULAS_DIR,
        index_path: str = INDEX_PATH
    ):
        """
        初始化多模态 RAG 引擎
        
        Args:
            chroma_db_path: ChromaDB 持久化路径
            collection_name: 向量集合名称
            figures_dir: 图片输出目录
            formulas_dir: 公式图片输出目录
            index_path: 多模态索引文件路径
        """
        # 确保数据根目录存在
        os.makedirs(DATA_BASE_ROOT, exist_ok=True)
        
        self.chroma_db_path = chroma_db_path
        self.collection_name = collection_name
        self.figures_dir = figures_dir
        self.formulas_dir = formulas_dir
        self.index_path = index_path
        
        print(f"[MultimodalRAG] 数据根目录: {os.path.abspath(DATA_BASE_ROOT)}")
        print(f"  • 向量库路径: {chroma_db_path}")
        print(f"  • 图片目录: {figures_dir}")
        print(f"  • 公式目录: {formulas_dir}")
        print(f"  • 索引文件: {index_path}")
        
        # 初始化 embeddings
        self.embeddings = DashScopeEmbeddings(
            model="text-embedding-v4",
            dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
        )
        
        # 初始化提取器
        self.figure_extractor = FigureExtractor(output_dir=figures_dir)
        self.formula_extractor = FormulaExtractor(output_dir=formulas_dir)
        
        # 初始化多模态索引
        self.multimodal_index = MultimodalIndex(index_path=index_path)
        
        # 向量库 (延迟加载)
        self.vectorstore = None
        
        # 文本分割器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        print("[MultimodalRAG] 初始化完成")
    
    def ingest_documents(self, folder_path: str, extract_multimodal: bool = True) -> None:
        """
        完整文档摄入流程
        
        Args:
            folder_path: 文档文件夹路径
            extract_multimodal: 是否提取图片和公式
        """
        print(f"\n{'='*60}")
        print(f"📁 开始摄入文档: {folder_path}")
        print(f"{'='*60}")
        
        all_documents = []
        all_figures = []
        all_formulas = []
        
        # 遍历目录
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                ext = os.path.splitext(file)[1].lower()
                
                try:
                    if ext == '.pdf':
                        # 加载 PDF 文本
                        loader = PyPDFLoader(file_path)
                        print(f"\n📄 处理 PDF: {file}")
                        documents = loader.load()
                        split_docs = self.text_splitter.split_documents(documents)
                        all_documents.extend(split_docs)
                        print(f"  ✓ 文本块: {len(split_docs)} 个")
                        
                        # 提取图片和公式
                        if extract_multimodal:
                            figures = self.figure_extractor.extract_figures(file_path)
                            all_figures.extend(figures)
                            print(f"  ✓ 图片: {len(figures)} 个")
                            
                            formulas = self.formula_extractor.extract_formulas(file_path)
                            all_formulas.extend(formulas)
                            print(f"  ✓ 公式: {len(formulas)} 个")
                        
                    elif ext == '.json':
                        loader = JSONLoader(file_path=file_path, jq_schema='.[]', text_content=False)
                        print(f"📊 加载 JSON: {file}")
                        documents = loader.load()
                        split_docs = self.text_splitter.split_documents(documents)
                        all_documents.extend(split_docs)
                        
                    elif ext == '.md':
                        loader = UnstructuredMarkdownLoader(file_path)
                        print(f"📝 加载 Markdown: {file}")
                        documents = loader.load()
                        split_docs = self.text_splitter.split_documents(documents)
                        all_documents.extend(split_docs)
                        
                    elif ext == '.txt':
                        loader = TextLoader(file_path, encoding='utf-8')
                        print(f"📃 加载 Text: {file}")
                        documents = loader.load()
                        split_docs = self.text_splitter.split_documents(documents)
                        all_documents.extend(split_docs)
                        
                except Exception as e:
                    print(f"  ✗ 错误处理 {file}: {str(e)}")
        
        if not all_documents:
            print("⚠️ 未找到可用文档!")
            return
        
        # 存储向量
        print(f"\n💾 存储 {len(all_documents)} 个文本块到向量库...")
        self.vectorstore = Chroma.from_documents(
            documents=all_documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.chroma_db_path
        )
        
        # 更新多模态索引
        if extract_multimodal:
            print(f"\n🔗 建立多模态索引...")
            
            for fig in all_figures:
                self.multimodal_index.add_figure(fig)
            
            for eq in all_formulas:
                self.multimodal_index.add_formula(eq)
            
            # 关联文本与图片/公式 (基于页码)
            self._link_content(all_documents, all_figures, all_formulas)
            
            # 保存索引
            self.multimodal_index.save()
        
        print(f"\n{'='*60}")
        print(f"✅ 文档摄入完成!")
        print(f"  - 文本块: {len(all_documents)}")
        print(f"  - 图片: {len(all_figures)}")
        print(f"  - 公式: {len(all_formulas)}")
        print(f"{'='*60}\n")
    
    def _link_content(
        self, 
        documents: List[Document], 
        figures: List[Dict], 
        formulas: List[Dict]
    ):
        """关联文本块与图片/公式"""
        # 按页码组织
        pages = {}
        
        for doc in documents:
            page = doc.metadata.get('page', -1)
            source = doc.metadata.get('source', '')
            key = f"{os.path.basename(source)}_{page}"
            if key not in pages:
                pages[key] = {'docs': [], 'figures': [], 'formulas': []}
            pages[key]['docs'].append(doc)
        
        for fig in figures:
            page = fig.get('page', -1)
            source = fig.get('source', '')
            key = f"{os.path.basename(source)}_{page}"
            if key not in pages:
                pages[key] = {'docs': [], 'figures': [], 'formulas': []}
            pages[key]['figures'].append(fig)
        
        for eq in formulas:
            page = eq.get('page', -1)
            source = eq.get('source', '')
            key = f"{os.path.basename(source)}_{page}"
            if key not in pages:
                pages[key] = {'docs': [], 'figures': [], 'formulas': []}
            pages[key]['formulas'].append(eq)
        
        # 建立关联
        link_count = 0
        for page_key, content in pages.items():
            for doc in content['docs']:
                chunk_id = self.multimodal_index._get_chunk_id(doc)
                
                # 关联同页的图片
                for fig in content['figures']:
                    self.multimodal_index.link_text_to_figure(chunk_id, fig['figure_id'])
                    link_count += 1
                
                # 关联同页的公式
                for eq in content['formulas']:
                    self.multimodal_index.link_text_to_formula(chunk_id, eq['formula_id'])
                    link_count += 1
        
        print(f"  ✓ 建立 {link_count} 个关联")
    
    def retrieve_context(
        self,
        query: str,
        k: int = 5,
        max_images: int = 6,
        source_filter: Optional[str] = None
    ) -> Tuple[str, List[str], List[str]]:
        """
        多模态检索
        
        Args:
            query: 查询文本
            k: 检索文本块数量
            max_images: 最大图片数量
            source_filter: 可选，按文档名筛选
            
        Returns:
            (文本上下文, 图片路径列表, 公式图片路径列表)
        """
        if self.vectorstore is None:
            self._load_vectorstore()
        
        if self.vectorstore is None:
            return "", [], []
        
        # 1. 检索文本
        docs = self.vectorstore.similarity_search(query, k=k)
        
        if not docs:
            return "", [], []
        
        # 2. 获取关联的图片和公式
        all_figures = []
        all_formulas = []
        
        # 策略1: 检测 query 中的 Figure/Formula 关键词
        fig_match = re.search(r'(Figure|Fig\.?)\s*(\d+)', query, re.IGNORECASE)
        if fig_match:
            fig_keyword = f"{fig_match.group(1)} {fig_match.group(2)}"
            caption_figs = self.multimodal_index.search_figures_by_caption(fig_keyword, source_filter)
            all_figures.extend(caption_figs)
        
        formula_match = re.search(r'(\d+\.\d+|\(\d+\)|\[\d+\])', query)
        if formula_match:
            formula_num = formula_match.group(1).strip('()[]')
            caption_formulas = self.multimodal_index.search_formulas_by_id(formula_num, source_filter)
            all_formulas.extend(caption_formulas)
        
        # 策略2: 基于检索到的文本块，按页查找
        for doc in docs:
            meta = doc.metadata or {}
            source = meta.get('source', '')
            page = meta.get('page', -1)
            
            if source and page >= 0:
                page_figs = self.multimodal_index.get_figures_by_page(os.path.basename(source), page)
                all_figures.extend(page_figs)
                
                page_formulas = self.multimodal_index.get_formulas_by_page(os.path.basename(source), page)
                all_formulas.extend(page_formulas)
            
            # 使用索引关联
            figures = self.multimodal_index.get_related_figures(doc)
            formulas = self.multimodal_index.get_related_formulas(doc)
            all_figures.extend(figures)
            all_formulas.extend(formulas)
        
        # 3. 去重
        unique_figures = self._deduplicate_by_id(all_figures, 'figure_id')
        unique_formulas = self._deduplicate_by_id(all_formulas, 'formula_id')
        
        # 4. 限制数量
        formula_paths = [f['image_path'] for f in unique_formulas[:max_images] if os.path.exists(f.get('image_path', ''))]
        remaining = max_images - len(formula_paths)
        figure_paths = [f['image_path'] for f in unique_figures[:remaining] if os.path.exists(f.get('image_path', ''))]
        
        # 5. 组装文本上下文
        context_parts = []
        for i, doc in enumerate(docs, 1):
            meta = doc.metadata or {}
            source = meta.get('source', '未知')
            page = meta.get('page', '?')
            source_name = os.path.basename(source) if source != '未知' else source
            context_parts.append(
                f"[文档{i}] 来源: {source_name}, 页码: {page}\n{doc.page_content}\n"
            )
        
        # 添加图片信息
        if unique_figures:
            context_parts.append("\n【相关图片】:")
            for fig in unique_figures[:remaining]:
                caption = fig.get('caption', fig['figure_id'])
                context_parts.append(f"- {caption} (页码: {fig['page']})")
        
        # 添加公式信息
        if unique_formulas:
            context_parts.append("\n【相关公式】:")
            for eq in unique_formulas[:max_images]:
                latex = eq.get('latex', '')
                context_text = eq.get('context', '')
                if latex:
                    context_parts.append(f"- {context_text} (页码: {eq['page']})")
                    context_parts.append(f"  LaTeX: ${latex}$")
                else:
                    context_parts.append(f"- {eq.get('text', '')} (页码: {eq['page']})")
        
        context_text = "\n".join(context_parts)
        
        print(f"[MultimodalRAG] 检索完成: {len(docs)} 文本块, {len(figure_paths)} 图片, {len(formula_paths)} 公式")
        
        return context_text, figure_paths, formula_paths
    
    def _deduplicate_by_id(self, items: List[Dict], id_key: str) -> List[Dict]:
        """按ID去重"""
        seen = set()
        unique = []
        for item in items:
            item_id = item.get(id_key)
            if item_id and item_id not in seen:
                seen.add(item_id)
                unique.append(item)
        return unique
    
    def _load_vectorstore(self):
        """加载已有的向量库"""
        try:
            if os.path.exists(self.chroma_db_path):
                self.vectorstore = Chroma(
                    collection_name=self.collection_name,
                    embedding_function=self.embeddings,
                    persist_directory=self.chroma_db_path
                )
                print(f"[MultimodalRAG] 向量库已加载")
        except Exception as e:
            print(f"[MultimodalRAG] 加载向量库失败: {e}")
            self.vectorstore = None
    
    def get_retriever(self, k: int = 4):
        """获取检索器"""
        if self.vectorstore is None:
            self._load_vectorstore()
        
        if self.vectorstore is None:
            return None
        
        return self.vectorstore.as_retriever(search_kwargs={"k": k})


# ========================================
# 兼容旧版本的函数接口
# ========================================

# 全局 RAG 实例
_rag_instance: Optional[MultimodalRAG] = None


def get_multimodal_rag() -> MultimodalRAG:
    """获取多模态 RAG 单例"""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = MultimodalRAG()
    return _rag_instance


def ingest_documents(folder_path: str, extract_multimodal: bool = True) -> None:
    """
    兼容旧版本的文档摄入函数
    
    Args:
        folder_path: 文档文件夹路径
        extract_multimodal: 是否提取图片和公式 (新参数)
    """
    rag = get_multimodal_rag()
    rag.ingest_documents(folder_path, extract_multimodal=extract_multimodal)


def get_retriever(k: int = 4):
    """
    兼容旧版本的检索器获取函数
    
    Args:
        k: 检索文档数量
        
    Returns:
        检索器对象
    """
    rag = get_multimodal_rag()
    return rag.get_retriever(k=k)


def retrieve_context(
    query: str, 
    k: int = 5, 
    max_images: int = 6
) -> Tuple[str, List[str], List[str]]:
    """
    多模态检索函数
    
    Args:
        query: 查询文本
        k: 检索文本块数量
        max_images: 最大图片数量
        
    Returns:
        (文本上下文, 图片路径列表, 公式图片路径列表)
    """
    rag = get_multimodal_rag()
    return rag.retrieve_context(query, k=k, max_images=max_images)
