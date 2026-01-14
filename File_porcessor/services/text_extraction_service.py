"""
Text Extraction Service - Robust & Database Ready
-------------------------------------------------
State-of-the-art Arabic processing with Unicode BiDi algorithm (UAX #9)
Per-page immediate processing for optimal quality
Version: 2.0.0
"""
import io
import logging
import re
import pdfplumber
import fitz  # PyMuPDF
from typing import Dict, List, Any, Optional

from services.arabic_bidi_processor import get_arabic_bidi_processor

logger = logging.getLogger(__name__)

DOCLING_AVAILABLE = False
try:
    from docling.document_converter import DocumentConverter
    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False

class TextExtractionService:
    def __init__(self):
        self.bidi_processor = get_arabic_bidi_processor()
        logger.info("📄 Text Extraction Service Online (BiDi v2.0)")

    async def extract_text_robust(self, pdf_bytes: bytes, pdf_metadata: Optional[Dict] = None) -> Dict[str, Any]:
        result = {
            "success": False, "text": "", "pages": [], 
            "metadata": {"total_pages": 0, "quality_score": 0.0, "extraction_method": "failed"}
        }
        
        try:
            # --- 1. EXTRACTION ---
            raw_result = None
            method = "unknown"

            # Prefer Docling (if available)
            if DOCLING_AVAILABLE:
                try:
                    raw_result = await self._extract_docling(pdf_bytes)
                    method = "docling"
                except Exception as e:
                    logger.error(f"Docling failed: {e}")

            # Fallback to Pdfplumber
            if not raw_result:
                try:
                    raw_result = await self._extract_pdfplumber(pdf_bytes)
                    method = "pdfplumber"
                except Exception as e:
                    logger.critical(f"Pdfplumber failed: {e}")
                    result['metadata']['error'] = str(e)
                    return result 

            # Extract PDF metadata if not provided
            if not pdf_metadata:
                pdf_metadata = await self._extract_pdf_metadata(pdf_bytes)
            
            # --- 2. PER-PAGE ARABIC PROCESSING (CRITICAL - Process immediately) ---
            processed_pages = []
            full_text_parts = []
            arabic_pages_fixed = 0
            total_confidence = 0.0
            
            for page_data in raw_result.get('pages', []):
                page_text = page_data.get('text', '')
                
                # Process page text with BiDi processor
                processed = self.bidi_processor.process_text(
                    page_text,
                    pdf_metadata=pdf_metadata,
                    force=False  # Use intelligent detection
                )
                
                # Process text blocks (for spatial linking)
                processed_blocks = []
                for block in page_data.get('text_blocks', []):
                    block_text = block.get('text', '')
                    if block_text:
                        block_processed = self.bidi_processor.process_text(
                            block_text,
                            pdf_metadata=pdf_metadata
                        )
                        processed_blocks.append({
                            'text': block_processed['text'],
                            'bbox': block.get('bbox'),
                            'was_fixed': block_processed['was_fixed']
                        })
                    else:
                        processed_blocks.append(block)
                
                # Build processed page
                processed_page = {
                    'page_num': page_data.get('page_num'),
                    'text': processed['text'],
                    'text_blocks': processed_blocks,
                    'page_width': page_data.get('page_width'),
                    'page_height': page_data.get('page_height'),
                    'arabic_fixed': processed['was_fixed'],
                    'processing_confidence': processed['confidence'],
                    'processing_method': processed['method']
                }
                
                processed_pages.append(processed_page)
                full_text_parts.append(processed['text'])
                
                if processed['was_fixed']:
                    arabic_pages_fixed += 1
                total_confidence += processed['confidence']
            
            # --- 3. ASSEMBLE RESULT ---
            result['success'] = True
            result['text'] = '\n\n'.join(full_text_parts)
            result['pages'] = processed_pages
            
            avg_confidence = total_confidence / len(processed_pages) if processed_pages else 0.0
            
            result['metadata'].update({
                'extraction_method': method,
                'total_pages': len(processed_pages),
                'is_arabic': arabic_pages_fixed > 0,
                'was_repaired': arabic_pages_fixed > 0,
                'arabic_pages_fixed': arabic_pages_fixed,
                'avg_processing_confidence': avg_confidence,
                'quality_score': self._calculate_quality_score(result['text'])
            })

            return result

        except BaseException as e:
            logger.critical(f"🔥 Critical Failure: {e}")
            result['success'] = False
            result['metadata']['error'] = str(e)
            return result

    # --- Engines ---

    async def _extract_docling(self, pdf_bytes: bytes) -> Dict:
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        try:
            converter = DocumentConverter()
            doc = converter.convert(tmp_path)
            full_text = ""
            try:
                full_text = str(doc.document.export_to_markdown()) if hasattr(doc.document, 'export_to_markdown') else str(doc.document)
            except: pass

            pages = []
            if hasattr(doc.document, 'pages'):
                for i, p in enumerate(doc.document.pages):
                    txt = p.text if hasattr(p, 'text') else ""
                    pages.append({"page_num": i+1, "text": txt, "text_blocks": []})
            if not pages: pages = [{"page_num": 1, "text": full_text, "text_blocks": []}]
            
            spatial = await self._get_spatial_data(pdf_bytes)
            self._merge_spatial(pages, spatial)
            return {"text": full_text, "pages": pages, "metadata": {}}
        finally:
            if os.path.exists(tmp_path): os.unlink(tmp_path)

    async def _extract_pdfplumber(self, pdf_bytes: bytes) -> Dict:
        pages = []
        full = []
        with io.BytesIO(pdf_bytes) as buffer:
            with pdfplumber.open(buffer) as pdf:
                for i, p in enumerate(pdf.pages, 1):
                    txt = p.extract_text() or ""
                    pages.append({
                        "page_num": i, "text": txt, 
                        "text_blocks": self._extract_blocks(p),
                        "page_width": float(p.width), "page_height": float(p.height)
                    })
                    full.append(txt)
        return {"text": "\n\n".join(full), "pages": pages, "metadata": {}}

    async def _get_spatial_data(self, pdf_bytes: bytes) -> List[Dict]:
        data = []
        try:
            with io.BytesIO(pdf_bytes) as buffer:
                with pdfplumber.open(buffer) as pdf:
                    for i, p in enumerate(pdf.pages, 1):
                        data.append({
                            "page_num": i, "blocks": self._extract_blocks(p),
                            "w": float(p.width), "h": float(p.height)
                        })
        except: pass
        return data

    def _extract_blocks(self, page) -> List[Dict]:
        try:
            words = page.extract_words(x_tolerance=2, y_tolerance=3)
            lines = []
            curr = []
            last_y = None
            for w in words:
                if last_y is None or abs(w['top'] - last_y) < 5:
                    curr.append(w)
                    last_y = w['top']
                else:
                    if curr: lines.append(curr)
                    curr = [w]
                    last_y = w['top']
            if curr: lines.append(curr)
            return [{
                "text": " ".join(w['text'] for w in line),
                "bbox": {"x0": min(w['x0'] for w in line), "y0": min(w['top'] for w in line), "x1": max(w['x1'] for w in line), "y1": max(w['bottom'] for w in line)}
            } for line in lines]
        except: return []

    def _merge_spatial(self, pages, spatial):
        for p in pages:
            match = next((s for s in spatial if s['page_num'] == p['page_num']), None)
            if match:
                p.update({'text_blocks': match['blocks'], 'page_width': match['w'], 'page_height': match['h']})
    
    async def _extract_pdf_metadata(self, pdf_bytes: bytes) -> Dict:
        """Extract PDF metadata for better Arabic detection"""
        metadata = {}
        try:
            with io.BytesIO(pdf_bytes) as buffer:
                doc = fitz.open(stream=buffer, filetype="pdf")
                if doc.metadata:
                    metadata = {
                        'Producer': doc.metadata.get('producer', ''),
                        'Creator': doc.metadata.get('creator', ''),
                        'Title': doc.metadata.get('title', ''),
                        'Author': doc.metadata.get('author', '')
                    }
                doc.close()
        except Exception as e:
            logger.debug(f"Could not extract PDF metadata: {e}")
        
        return metadata
    
    def _calculate_quality_score(self, text: str) -> float:
        """Calculate text quality score"""
        if not text or len(text) < 10:
            return 0.0
        
        try:
            quality = 1.0
            
            # Check for excessive garbage characters
            if len(text) > 100:
                garbage = len(re.findall(r'[^\w\s\u0600-\u06FF]', text))
                garbage_ratio = garbage / len(text)
                if garbage_ratio > 0.4:
                    quality *= 0.5
            
            # Check for reasonable word count
            words = text.split()
            if len(words) < 5:
                quality *= 0.7
            
            # Check Arabic character percentage (if Arabic text)
            arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
            if arabic_chars > 0:
                arabic_ratio = arabic_chars / len(text)
                # If text has Arabic but ratio is very low, might be mixed content
                if arabic_ratio < 0.1 and arabic_chars < 10:
                    quality *= 0.9
            
            return min(quality, 1.0)
        except Exception as e:
            logger.warning(f"Quality score calculation failed: {e}")
            return 0.5

_service: Optional[TextExtractionService] = None
def get_text_extraction_service() -> TextExtractionService:
    global _service
    if _service is None: _service = TextExtractionService()
    return _service