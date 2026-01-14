"""
Marker PDF Extractor - Highest accuracy extraction method
Supports Arabic, English, tables, equations, and preserves layout
"""
import io
import logging
from typing import Dict, Optional
import asyncio

logger = logging.getLogger(__name__)

# Try to import Marker
try:
    from marker.convert import convert_single_pdf
    from marker.models import load_all_models
    MARKER_AVAILABLE = True
except ImportError:
    MARKER_AVAILABLE = False
    logger.warning("⚠️ Marker not installed. Install with: pip install marker-pdf")


class MarkerExtractor:
    """Marker-based PDF extraction - highest accuracy for Arabic and English"""
    
    def __init__(self):
        self.models = None
        self.is_loaded = False
    
    async def load_models(self):
        """Load Marker models asynchronously"""
        if not MARKER_AVAILABLE:
            raise ImportError("Marker is not installed")
        
        if self.is_loaded:
            return
        
        try:
            logger.info("🔄 Loading Marker models (first time may take a few minutes)...")
            # Run model loading in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            self.models = await loop.run_in_executor(
                None, 
                lambda: load_all_models()
            )
            self.is_loaded = True
            logger.info("✅ Marker models loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load Marker models: {e}")
            raise
    
    async def extract(self, file_content: bytes, lang: str = "ar") -> Dict:
        """
        Extract text from PDF using Marker
        
        Args:
            file_content: PDF file bytes
            lang: Language code ('ar' or 'en')
        
        Returns:
            Dict with 'text', 'page_count', 'full_text' (with markdown)
        """
        if not MARKER_AVAILABLE:
            raise ImportError("Marker is not installed")
        
        if not self.is_loaded:
            await self.load_models()
        
        try:
            # Save to temporary file for Marker
            import tempfile
            import os
            
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(file_content)
                tmp_path = tmp_file.name
            
            try:
                # Convert PDF using Marker
                loop = asyncio.get_event_loop()
                full_text, images, out_meta = await loop.run_in_executor(
                    None,
                    lambda: convert_single_pdf(
                        tmp_path,
                        self.models,
                        lang=lang
                    )
                )
                
                # Extract page count from metadata
                page_count = out_meta.get("pages", 0)
                
                # Clean extracted text
                text = self._clean_marker_output(full_text)
                
                logger.info(f"✅ Marker extraction: {len(text)} chars, {page_count} pages")
                
                return {
                    "text": text,
                    "page_count": page_count,
                    "full_text": full_text,  # Keep markdown version
                    "images": images,
                    "metadata": out_meta
                }
            
            finally:
                # Clean up temp file
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        
        except Exception as e:
            logger.error(f"❌ Marker extraction failed: {e}")
            raise
    
    def _clean_marker_output(self, text: str) -> str:
        """Clean Marker output while preserving structure"""
        if not text:
            return ""
        
        # Marker outputs markdown - convert to plain text but preserve structure
        # Remove markdown headers but keep content
        text = text.replace('###', '').replace('##', '').replace('#', '')
        
        # Clean up excessive whitespace
        import re
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        
        return text.strip()


# Global instance
_marker_extractor = None

async def get_marker_extractor() -> Optional[MarkerExtractor]:
    """Get or create Marker extractor instance"""
    global _marker_extractor
    
    if not MARKER_AVAILABLE:
        return None
    
    if _marker_extractor is None:
        _marker_extractor = MarkerExtractor()
        await _marker_extractor.load_models()
    
    return _marker_extractor

