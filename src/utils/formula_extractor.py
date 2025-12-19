"""
PDF公式提取器 (基于编号查找)
先找公式编号,再向左查找公式内容
"""
import fitz  # PyMuPDF
from typing import List, Dict, Optional, Tuple
import os
import re
import json


class FormulaExtractor:
    """PDF公式提取器 - 使用OCR识别公式"""
    
    def __init__(self, output_dir: str = "./data_base/formulas"):
        """
        初始化公式提取器
        
        Args:
            output_dir: 公式图片输出目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 初始化Pix2Text (可选)
        self.p2t = None
        self._init_pix2text()
        
        # 初始化缓存
        self.cache_file = os.path.join(output_dir, "ocr_cache.json")
        self.ocr_cache = {}
        self._load_cache()
        
        print(f"[FormulaExtractor] 初始化完成, 输出目录: {output_dir}")

    def _load_cache(self):
        """加载OCR缓存"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    self.ocr_cache = json.load(f)
            except Exception as e:
                print(f"[FormulaExtractor] 加载缓存失败: {e}")
                self.ocr_cache = {}

    def _save_cache(self):
        """保存OCR缓存"""
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.ocr_cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[FormulaExtractor] 保存缓存失败: {e}")
    
    def _init_pix2text(self):
        """初始化Pix2Text"""
        try:
            from pix2text import Pix2Text
            print("[FormulaExtractor] 加载Pix2Text模型...")
            self.p2t = Pix2Text.from_config()
            print("[FormulaExtractor] ✓ Pix2Text加载成功")
        except ImportError:
            print("[FormulaExtractor] ⚠ Pix2Text未安装,将使用基础文本提取")
            print("  安装命令: pip install pix2text[multilingual]")
            self.p2t = None
        except Exception as e:
            print(f"[FormulaExtractor] ⚠ Pix2Text加载失败: {e}")
            self.p2t = None
    
    def extract_formulas(self, pdf_path: str) -> List[Dict]:
        """
        提取PDF中的公式
        
        策略:
        1. 查找所有公式编号块 (X.Y)
        2. 向左查找相邻的数学表达式块
        3. 合并公式内容和编号
        4. OCR识别转LaTeX
        
        Args:
            pdf_path: PDF文件路径
            
        Returns:
            公式元数据列表
        """
        if not os.path.exists(pdf_path):
            print(f"[FormulaExtractor] PDF文件不存在: {pdf_path}")
            return []
        
        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            print(f"[FormulaExtractor] 打开PDF失败: {pdf_path}, 错误: {e}")
            return []
        
        formulas = []
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        
        print(f"[FormulaExtractor] 开始提取: {pdf_path} (共{len(doc)}页)")
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_rect = page.rect
            page_width = page_rect.width
            
            try:
                blocks = page.get_text("dict")["blocks"]
            except Exception as e:
                print(f"[FormulaExtractor] 获取文本块失败 (页{page_num}): {e}")
                continue
            
            equation_numbers = self._find_equation_numbers(blocks, page_width)
            
            for eq_num_info in equation_numbers:
                eq_num = eq_num_info['number']
                eq_block_idx = eq_num_info['block_idx']
                eq_bbox = eq_num_info['bbox']
                
                formula_blocks = self._find_formula_content(
                    blocks, eq_block_idx, eq_bbox, page_width
                )
                
                using_fallback = False
                if not formula_blocks:
                    fallback_bbox = self._get_fallback_bbox(eq_bbox, page_rect)
                    if fallback_bbox:
                        merged_bbox = fallback_bbox
                        using_fallback = True
                    else:
                        continue
                else:
                    merged_bbox = self._merge_bboxes([b['bbox'] for b in formula_blocks] + [eq_bbox])
                
                formula_id = f"{base_name}_eq_p{page_num}_{eq_num.replace('.', '_')}"
                
                image_path = self._render_formula_region(page, merged_bbox, formula_id)
                
                if not image_path:
                    continue
                
                if self.p2t:
                    latex = self._ocr_formula(image_path)
                else:
                    latex = ""
                
                if using_fallback and len(latex) < 3:
                    if os.path.exists(image_path):
                        os.remove(image_path)
                    continue

                if formula_blocks:
                    text_parts = [self._extract_block_text(b) for b in formula_blocks]
                    text = " ".join(text_parts) + f" ({eq_num})"
                else:
                    text = f"{latex} ({eq_num})"
                
                context = self._extract_context(blocks, eq_block_idx)
                
                formulas.append({
                    'formula_id': formula_id,
                    'page': page_num,
                    'bbox': list(merged_bbox),
                    'image_path': image_path,
                    'text': text.strip(),
                    'latex': latex,
                    'context': context,
                    'source': pdf_path
                })
        
        doc.close()
        self._save_cache()
        print(f"[FormulaExtractor] 提取完成: {len(formulas)} 个公式")
        return formulas
    
    def _get_fallback_bbox(self, eq_bbox: tuple, page_rect) -> Optional[tuple]:
        """获取视觉回退边界框"""
        eq_x0, eq_y0, eq_x1, eq_y1 = eq_bbox
        
        page_width = page_rect.width
        margin_left = 5
        
        if eq_x0 < margin_left + 10:
            return None
            
        region_x0 = margin_left
        region_x1 = eq_x1
        
        height_padding = 20
        region_y0 = max(0, eq_y0 - height_padding)
        region_y1 = min(page_rect.height, eq_y1 + height_padding)
        
        if eq_x0 > page_width / 2:
            region_x0 = max(margin_left, page_width / 2)
            
        return (region_x0, region_y0, region_x1, region_y1)
    
    def _find_equation_numbers(self, blocks: List[Dict], page_width: float) -> List[Dict]:
        """查找所有公式编号块"""
        equation_numbers = []
        
        for idx, block in enumerate(blocks):
            if block.get("type") != 0:
                continue
            
            text = self._extract_block_text(block)
            bbox = block.get("bbox")
            
            if not text or not bbox:
                continue
            
            match = re.match(r'^\s*\((\d+(?:\.\d+)?)\)\s*$', text)
            if not match:
                match = re.match(r'^\s*\[(\d+(?:\.\d+)?)\]\s*$', text)
                if not match:
                    continue
            
            x0 = bbox[0]
            
            if page_width > 0 and x0 < page_width * 0.6:
                continue
            
            equation_numbers.append({
                'number': match.group(1),
                'block_idx': idx,
                'bbox': bbox,
                'text': text
            })
        
        return equation_numbers
    
    def _find_formula_content(
        self,
        blocks: List[Dict],
        eq_block_idx: int,
        eq_bbox: tuple,
        page_width: float
    ) -> List[Dict]:
        """查找公式编号左侧的公式内容"""
        eq_y0, eq_y1 = eq_bbox[1], eq_bbox[3]
        eq_y_center = (eq_y0 + eq_y1) / 2
        eq_x0 = eq_bbox[0]
        
        formula_blocks = []
        
        for idx, block in enumerate(blocks):
            if block.get("type") != 0:
                continue
            
            if idx >= eq_block_idx:
                continue
            
            bbox = block.get("bbox")
            if not bbox:
                continue
            
            x0, y0, x1, y1 = bbox
            y_center = (y0 + y1) / 2
            
            y_distance = abs(y_center - eq_y_center)
            if y_distance > 60:
                continue
            
            if x0 >= eq_x0:
                continue
            
            text = self._extract_block_text(block)
            
            if self._has_math_features(text):
                formula_blocks.append({
                    'idx': idx,
                    'bbox': bbox,
                    'text': text,
                    'block': block
                })
        
        formula_blocks.sort(key=lambda b: b['bbox'][0])
        
        return formula_blocks
    
    def _has_math_features(self, text: str) -> bool:
        """检查文本是否包含数学特征"""
        if not text or len(text) < 2:
            return False
        
        if re.match(r'^\s*\d+\.\s+[A-Z]', text):
            return False
        
        if any(kw in text for kw in ['IEEE', 'J.', 'Circuits', 'Trans.', 'Proc.', 'pp.', 'vol.']):
            return False
        
        math_symbols = ['≈', '×', '÷', '/', '=', '∫', '∑', '±', '→']
        has_symbol = any(s in text for s in math_symbols)
        
        has_subscript = bool(re.search(r'[A-Z][A-Z_]*\s*[₀₁₂₃₄₅₆₇₈₉]|[A-Z]\s*S\d|[A-Z]_[A-Z0-9]', text))
        
        has_variables = bool(re.search(r'\b[A-Z]\s+[A-Z]?\d+\b', text))
        
        return has_symbol or has_subscript or has_variables
    
    def _merge_bboxes(self, bboxes: List[tuple]) -> tuple:
        """合并多个bbox"""
        if not bboxes:
            return (0, 0, 0, 0)
        
        x0 = min(b[0] for b in bboxes)
        y0 = min(b[1] for b in bboxes)
        x1 = max(b[2] for b in bboxes)
        y1 = max(b[3] for b in bboxes)
        
        return (x0, y0, x1, y1)
    
    def _extract_block_text(self, block: Dict) -> str:
        """从文本块中提取文本"""
        if isinstance(block, dict) and 'block' in block:
            block = block['block']
        text = ""
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text += span.get("text", "") + " "
        return text.strip()
    
    def _render_formula_region(
        self, 
        page, 
        bbox: tuple, 
        formula_id: str
    ) -> Optional[str]:
        """渲染公式区域为高清图像"""
        try:
            x0, y0, x1, y1 = bbox
            width = x1 - x0
            height = y1 - y0
            margin = 0.15
            
            clip_rect = fitz.Rect(
                max(0, x0 - width * margin),
                max(0, y0 - height * margin),
                x1 + width * margin,
                y1 + height * margin
            )
            
            mat = fitz.Matrix(2.0, 2.0)
            pix = page.get_pixmap(matrix=mat, clip=clip_rect)
            
            image_path = os.path.join(self.output_dir, f"{formula_id}.png")
            pix.save(image_path)
            
            return image_path
            
        except Exception as e:
            print(f"[FormulaExtractor] 渲染公式失败 ({formula_id}): {e}")
            return None
    
    def _ocr_formula(self, image_path: str) -> str:
        """使用Pix2Text OCR识别公式"""
        if not self.p2t:
            return ""
        
        filename = os.path.basename(image_path)
        if filename in self.ocr_cache:
            return self.ocr_cache[filename]
        
        try:
            from PIL import Image
            
            with Image.open(image_path) as img:
                w, h = img.size
                max_dim = 800
                
                if w > max_dim or h > max_dim:
                    scale = max_dim / max(w, h)
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    result = self.p2t.recognize_formula(img_resized)
                else:
                    result = self.p2t.recognize_formula(img)
            
            if isinstance(result, dict):
                latex = result.get('text', result.get('latex', ''))
            else:
                latex = str(result)
            
            clean_latex = latex.strip()
            self.ocr_cache[filename] = clean_latex
            return clean_latex
            
        except Exception as e:
            print(f"[FormulaExtractor] OCR识别失败 ({os.path.basename(image_path)}): {e}")
            return ""
    
    def _extract_context(self, blocks: List[Dict], current_idx: int) -> str:
        """提取公式的上下文"""
        if current_idx > 0:
            prev_block = blocks[current_idx - 1]
            if prev_block.get("type") == 0:
                text = self._extract_block_text({'block': prev_block})
                sentences = text.split('。')
                if sentences:
                    return sentences[-1].strip()[:100]
        
        if current_idx + 1 < len(blocks):
            next_block = blocks[current_idx + 1]
            if next_block.get("type") == 0:
                text = self._extract_block_text({'block': next_block})
                sentences = text.split('。')
                if sentences:
                    return sentences[0].strip()[:100]
        
        return ""


if __name__ == "__main__":
    extractor = FormulaExtractor()
    
    test_pdf = "../documents/LDO.pdf"
    if os.path.exists(test_pdf):
        formulas = extractor.extract_formulas(test_pdf)
        print(f"\n提取结果 (前10个):")
        for eq in formulas[:10]:
            print(f"\n  - {eq['formula_id']}:")
            print(f"    文本: {eq['text'][:60]}...")
            if eq['latex']:
                print(f"    LaTeX: {eq['latex'][:80]}...")
    else:
        print(f"测试PDF不存在: {test_pdf}")
