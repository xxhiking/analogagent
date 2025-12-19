"""
PDF Processor for Multimodal Content Extraction
Consolidates formula and figure extraction from PDFs.
"""
import os
import re
import fitz  # PyMuPDF
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import hashlib
import json


class PDFProcessor:
    """
    Unified PDF processor that extracts formulas (as LaTeX) and figures (as images).
    Consolidates logic from formula_extractor_ocr.py and figure_extractor.py.
    """
    
    def __init__(self, 
                 figures_dir: str = "../chroma_db/figures",
                 formulas_dir: str = "../chroma_db/formulas"):
        """
        Initialize the PDF processor.
        
        Args:
            figures_dir: Directory to save extracted figures
            formulas_dir: Directory to save formula images and cache
        """
        self.figures_dir = figures_dir
        self.formulas_dir = formulas_dir
        
        # Create directories
        os.makedirs(figures_dir, exist_ok=True)
        os.makedirs(formulas_dir, exist_ok=True)
        
        # Initialize Pix2Text for OCR (optional)
        self.p2t = None
        self._init_pix2text()
        
        # OCR cache for formulas
        self.cache_file = os.path.join(formulas_dir, "ocr_cache.json")
        self.ocr_cache = self._load_cache()
        
        print(f"[PDFProcessor] Initialized")
        print(f"  - Figures directory: {figures_dir}")
        print(f"  - Formulas directory: {formulas_dir}")
        print(f"  - OCR cache: {len(self.ocr_cache)} entries")
    
    def _init_pix2text(self):
        """Initialize Pix2Text for formula OCR (optional)."""
        try:
            from pix2text import Pix2Text
            print("[PDFProcessor] Loading Pix2Text model...")
            self.p2t = Pix2Text.from_config()
            print("[PDFProcessor] ✓ Pix2Text loaded successfully")
        except ImportError:
            print("[PDFProcessor] ⚠ Pix2Text not installed, formula extraction will be limited")
            print("  Install with: pip install pix2text[multilingual]")
        except Exception as e:
            print(f"[PDFProcessor] ⚠ Pix2Text loading failed: {e}")
    
    def _load_cache(self) -> Dict:
        """Load OCR cache from disk."""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"[PDFProcessor] Cache loading error: {e}")
        return {}
    
    def _save_cache(self):
        """Save OCR cache to disk."""
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.ocr_cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[PDFProcessor] Cache saving error: {e}")
    
    def extract_content(self, pdf_path: str) -> List[Dict]:
        """
        Extract multimodal content (formulas and figures) from a PDF.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of content items, each with:
            {
                'type': 'formula' | 'figure',
                'id': unique identifier,
                'page': page number,
                'bbox': [x0, y0, x1, y1],
                'image_path': path to saved image,
                'latex': LaTeX code (for formulas),
                'caption': caption text (for figures),
                'source': source PDF path
            }
        """
        if not os.path.exists(pdf_path):
            print(f"[PDFProcessor] PDF not found: {pdf_path}")
            return []
        
        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            print(f"[PDFProcessor] Failed to open PDF: {e}")
            return []
        
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        all_items = []
        
        print(f"[PDFProcessor] Processing: {pdf_path} ({len(doc)} pages)")
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Extract formulas
            formulas = self._extract_formulas_from_page(page, page_num, base_name, pdf_path)
            all_items.extend(formulas)
            
            # Extract figures
            figures = self._extract_figures_from_page(page, page_num, base_name, pdf_path)
            all_items.extend(figures)
        
        doc.close()
        
        # Save cache
        self._save_cache()
        
        print(f"[PDFProcessor] Extraction complete:")
        print(f"  - Formulas: {sum(1 for x in all_items if x['type'] == 'formula')}")
        print(f"  - Figures: {sum(1 for x in all_items if x['type'] == 'figure')}")
        
        return all_items
    
    def _extract_formulas_from_page(self, page, page_num: int, 
                                   base_name: str, pdf_path: str) -> List[Dict]:
        """
        Extract formulas from a single page.
        Strategy: Find equation numbers like (3.1), then locate adjacent math content.
        """
        formulas = []
        page_rect = page.rect
        page_width = page_rect.width
        
        try:
            blocks = page.get_text("dict")["blocks"]
        except Exception as e:
            print(f"[PDFProcessor] Failed to get text blocks (page {page_num}): {e}")
            return []
        
        # Find equation numbers
        equation_numbers = self._find_equation_numbers(blocks, page_width)
        
        for eq_num_info in equation_numbers:
            eq_num = eq_num_info['number']
            eq_block_idx = eq_num_info['block_idx']
            eq_bbox = eq_num_info['bbox']
            
            # Find formula content to the left
            formula_blocks = self._find_formula_content(blocks, eq_block_idx, eq_bbox, page_width)
            
            # Fallback: if no text blocks found, use visual region
            if not formula_blocks:
                merged_bbox = self._get_fallback_bbox(eq_bbox, page_rect)
                if not merged_bbox:
                    continue
            else:
                # Merge bboxes
                merged_bbox = self._merge_bboxes([b['bbox'] for b in formula_blocks] + [eq_bbox])
            
            # Generate formula ID
            formula_id = f"{base_name}_eq_p{page_num}_{eq_num.replace('.', '_')}"
            
            # Render formula region as image
            image_path = self._render_formula_region(page, merged_bbox, formula_id)
            if not image_path:
                continue
            
            # OCR to LaTeX
            latex_code = self._ocr_formula(image_path, formula_id)
            
            formulas.append({
                'type': 'formula',
                'id': formula_id,
                'page': page_num,
                'bbox': list(merged_bbox),
                'image_path': image_path,
                'latex': latex_code,
                'equation_number': eq_num,
                'source': pdf_path
            })
        
        return formulas
    
    def _find_equation_numbers(self, blocks: List[Dict], page_width: float) -> List[Dict]:
        """Find equation numbers like (3.1), (3.2) on the right side of the page."""
        eq_numbers = []
        
        # Pattern: (digit.digit) or (digit.digit.digit)
        pattern = re.compile(r'^\((\d+\.\d+(?:\.\d+)?)\)$')
        
        for idx, block in enumerate(blocks):
            if block.get("type") != 0:  # Only text blocks
                continue
            
            x0, y0, x1, y1 = block["bbox"]
            
            # Must be on the right side (>60% of page width)
            if x0 < page_width * 0.6:
                continue
            
            # Extract text
            text = ""
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text += span.get("text", "")
            
            text = text.strip()
            
            # Match pattern
            match = pattern.match(text)
            if match:
                eq_numbers.append({
                    'number': match.group(1),
                    'block_idx': idx,
                    'bbox': block["bbox"]
                })
        
        return eq_numbers
    
    def _find_formula_content(self, blocks: List[Dict], eq_idx: int, 
                             eq_bbox: Tuple, page_width: float) -> List[Dict]:
        """Find formula content blocks to the left of the equation number."""
        formula_blocks = []
        eq_y_center = (eq_bbox[1] + eq_bbox[3]) / 2
        
        for idx in range(eq_idx - 1, max(-1, eq_idx - 5), -1):
            block = blocks[idx]
            if block.get("type") != 0:
                continue
            
            bbox = block["bbox"]
            y_center = (bbox[1] + bbox[3]) / 2
            
            # Must be roughly on the same line (±20 pixels)
            if abs(y_center - eq_y_center) > 20:
                continue
            
            # Must be to the left
            if bbox[2] >= eq_bbox[0]:
                continue
            
            formula_blocks.append({
                'bbox': bbox,
                'block': block
            })
        
        return formula_blocks
    
    def _get_fallback_bbox(self, eq_bbox: Tuple, page_rect) -> Optional[Tuple]:
        """Generate a fallback bbox for formulas without text blocks."""
        x0, y0, x1, y1 = eq_bbox
        
        # Expand left
        expanded_x0 = max(page_rect.x0, x0 - 300)
        expanded_y0 = max(page_rect.y0, y0 - 10)
        expanded_y1 = min(page_rect.y1, y1 + 10)
        
        return (expanded_x0, expanded_y0, x1, expanded_y1)
    
    def _merge_bboxes(self, bboxes: List[Tuple]) -> Tuple:
        """Merge multiple bounding boxes into one."""
        x0 = min(b[0] for b in bboxes)
        y0 = min(b[1] for b in bboxes)
        x1 = max(b[2] for b in bboxes)
        y1 = max(b[3] for b in bboxes)
        return (x0, y0, x1, y1)
    
    def _render_formula_region(self, page, bbox: Tuple, formula_id: str) -> Optional[str]:
        """Render a region of the page as an image."""
        try:
            rect = fitz.Rect(bbox)
            pix = page.get_pixmap(clip=rect, dpi=150)
            image_path = os.path.join(self.formulas_dir, f"{formula_id}.png")
            pix.save(image_path)
            return image_path
        except Exception as e:
            print(f"[PDFProcessor] Failed to render formula {formula_id}: {e}")
            return None
    
    def _ocr_formula(self, image_path: str, formula_id: str) -> str:
        """Use OCR to convert formula image to LaTeX."""
        # Check cache
        if formula_id in self.ocr_cache:
            return self.ocr_cache[formula_id]
        
        if not self.p2t:
            latex = "[LaTeX unavailable - Pix2Text not installed]"
        else:
            try:
                result = self.p2t.recognize(image_path, resized_shape=800)
                
                if isinstance(result, list):
                    latex = " ".join([r.get("text", "") for r in result])
                elif isinstance(result, dict):
                    latex = result.get("text", "")
                else:
                    latex = str(result)
                
                latex = latex.strip()
                
                if not latex:
                    latex = "[Empty OCR result]"
                    
            except Exception as e:
                print(f"[PDFProcessor] OCR failed for {formula_id}: {e}")
                latex = f"[OCR error: {str(e)}]"
        
        # Cache result
        self.ocr_cache[formula_id] = latex
        return latex
    
    def _extract_figures_from_page(self, page, page_num: int, 
                                  base_name: str, pdf_path: str) -> List[Dict]:
        """Extract figures from a single page."""
        figures = []
        
        # Extract bitmap images
        image_list = page.get_images(full=True)
        
        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]
            
            try:
                base_image = page.parent.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                
                # Validate image size (skip tiny images)
                if len(image_bytes) < 5000:  # Skip images < 5KB
                    continue
                
                # Generate figure ID
                figure_id = f"{base_name}_fig_p{page_num}_i{img_index}"
                image_path = os.path.join(self.figures_dir, f"{figure_id}.{image_ext}")
                
                # Save image
                with open(image_path, "wb") as f:
                    f.write(image_bytes)
                
                # Extract caption
                caption = self._extract_caption_near_image(page, xref)
                
                # Get image bbox
                bbox = self._get_image_bbox(page, xref)
                
                figures.append({
                    'type': 'figure',
                    'id': figure_id,
                    'page': page_num,
                    'bbox': bbox,
                    'image_path': image_path,
                    'caption': caption,
                    'size_kb': len(image_bytes) // 1024,
                    'source': pdf_path
                })
                
            except Exception as e:
                print(f"[PDFProcessor] Failed to extract figure (page {page_num}, idx {img_index}): {e}")
                continue
        
        return figures
    
    def _extract_caption_near_image(self, page, xref: int) -> str:
        """Extract caption near an image (simplified logic)."""
        try:
            # Get text blocks
            blocks = page.get_text("dict")["blocks"]
            
            # Look for "Figure" or "Fig." patterns
            pattern = re.compile(r'(Figure|Fig\.?)\s+\d+', re.IGNORECASE)
            
            for block in blocks:
                if block.get("type") != 0:
                    continue
                
                text = ""
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text += span.get("text", "") + " "
                
                text = text.strip()
                
                if pattern.search(text):
                    # Found a caption
                    return text[:200]  # Limit length
            
            return ""
            
        except Exception as e:
            return ""
    
    def _get_image_bbox(self, page, xref: int) -> List[float]:
        """Get bounding box of an image on the page."""
        try:
            # Get all image rectangles
            image_list = page.get_image_rects(xref)
            if image_list:
                rect = image_list[0]  # First occurrence
                return [rect.x0, rect.y0, rect.x1, rect.y1]
        except:
            pass
        
        # Fallback: return page rect
        return [0, 0, page.rect.width, page.rect.height]
