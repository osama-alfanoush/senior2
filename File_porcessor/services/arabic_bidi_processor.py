#!/usr/bin/env python3
"""
Arabic Text Processor - Fast & Production-Ready  
Two-pass reversal: Full reverse + English phrase fix
Version: 5.3.0 - Fixed: Reverses English phrases (not just words)
"""
import re
import logging
import unicodedata
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class ArabicBiDiProcessor:
    """Fast Arabic text processor with two-pass reversal"""
    
    def __init__(self):
        """Initialize processor with precompiled patterns"""
        # Precompile regex patterns for speed
        self.arabic_pattern = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFE70-\uFEFF]')
        self.multi_space_pattern = re.compile(r'  +')
        
        # Pattern to match English phrases (consecutive English words/punctuation)
        # This will match: "Anatomy & Physiology", "Histological Organization of the Digestive Tract", etc.
        self.english_phrase_pattern = re.compile(r'[a-zA-Z][a-zA-Z0-9\s\-&,.:;()]*[a-zA-Z0-9)]')
        
        # Build translation table for Presentation Forms (U+FE70-U+FEFF → U+0600-U+06FF)
        self.presentation_forms_table = str.maketrans({
            # Alef family
            '\uFE8D': '\u0627', '\uFE8E': '\u0627',
            # Ba family
            '\uFE8F': '\u0628', '\uFE90': '\u0628', '\uFE91': '\u0628', '\uFE92': '\u0628',
            # Ta family
            '\uFE95': '\u062A', '\uFE96': '\u062A', '\uFE97': '\u062A', '\uFE98': '\u062A',
            # Tha family
            '\uFE99': '\u062B', '\uFE9A': '\u062B', '\uFE9B': '\u062B', '\uFE9C': '\u062B',
            # Jeem family
            '\uFE9D': '\u062C', '\uFE9E': '\u062C', '\uFE9F': '\u062C', '\uFEA0': '\u062C',
            # Ha family
            '\uFEA1': '\u062D', '\uFEA2': '\u062D', '\uFEA3': '\u062D', '\uFEA4': '\u062D',
            # Kha family
            '\uFEA5': '\u062E', '\uFEA6': '\u062E', '\uFEA7': '\u062E', '\uFEA8': '\u062E',
            # Dal family
            '\uFEA9': '\u062F', '\uFEAA': '\u062F',
            # Thal family
            '\uFEAB': '\u0630', '\uFEAC': '\u0630',
            # Ra family
            '\uFEAD': '\u0631', '\uFEAE': '\u0631',
            # Zay family
            '\uFEAF': '\u0632', '\uFEB0': '\u0632',
            # Seen family
            '\uFEB1': '\u0633', '\uFEB2': '\u0633', '\uFEB3': '\u0633', '\uFEB4': '\u0633',
            # Sheen family
            '\uFEB5': '\u0634', '\uFEB6': '\u0634', '\uFEB7': '\u0634', '\uFEB8': '\u0634',
            # Sad family
            '\uFEB9': '\u0635', '\uFEBA': '\u0635', '\uFEBB': '\u0635', '\uFEBC': '\u0635',
            # Dad family
            '\uFEBD': '\u0636', '\uFEBE': '\u0636', '\uFEBF': '\u0636', '\uFEC0': '\u0636',
            # Taa family
            '\uFEC1': '\u0637', '\uFEC2': '\u0637', '\uFEC3': '\u0637', '\uFEC4': '\u0637',
            # Zaa family
            '\uFEC5': '\u0638', '\uFEC6': '\u0638', '\uFEC7': '\u0638', '\uFEC8': '\u0638',
            # Ain family
            '\uFEC9': '\u0639', '\uFECA': '\u0639', '\uFECB': '\u0639', '\uFECC': '\u0639',
            # Ghain family
            '\uFECD': '\u063A', '\uFECE': '\u063A', '\uFECF': '\u063A', '\uFED0': '\u063A',
            # Faa family
            '\uFED1': '\u0641', '\uFED2': '\u0641', '\uFED3': '\u0641', '\uFED4': '\u0641',
            # Qaf family
            '\uFED5': '\u0642', '\uFED6': '\u0642', '\uFED7': '\u0642', '\uFED8': '\u0642',
            # Kaf family
            '\uFED9': '\u0643', '\uFEDA': '\u0643', '\uFEDB': '\u0643', '\uFEDC': '\u0643',
            # Lam family
            '\uFEDD': '\u0644', '\uFEDE': '\u0644', '\uFEDF': '\u0644', '\uFEE0': '\u0644',
            # Meem family
            '\uFEE1': '\u0645', '\uFEE2': '\u0645', '\uFEE3': '\u0645', '\uFEE4': '\u0645',
            # Noon family
            '\uFEE5': '\u0646', '\uFEE6': '\u0646', '\uFEE7': '\u0646', '\uFEE8': '\u0646',
            # Ha family (end)
            '\uFEE9': '\u0647', '\uFEEA': '\u0647', '\uFEEB': '\u0647', '\uFEEC': '\u0647',
            # Waw family
            '\uFEED': '\u0648', '\uFEEE': '\u0648',
            # Ya family
            '\uFEEF': '\u064A', '\uFEF0': '\u064A', '\uFEF1': '\u064A',
            '\uFEF2': '\u064A', '\uFEF3': '\u064A', '\uFEF4': '\u064A',
            # BiDi control characters (remove)
            '\u200F': '', '\u200E': '', '\u202A': '', '\u202B': '',
            '\u202C': '', '\u202D': '', '\u202E': '',
            # Zero-width characters (remove)
            '\u200b': '', '\ufeff': '',
            # Ha variants (normalize to standard ha)
            '\u06BE': '\u0647', '\u06C1': '\u0647',
        })
        
        # Lam-Alef ligatures (expand to two characters)
        self.lam_alef_ligatures = {
            '\uFEF5': '\u0644\u0627', '\uFEF6': '\u0644\u0627',
            '\uFEF7': '\u0644\u0623', '\uFEF8': '\u0644\u0623',
            '\uFEF9': '\u0644\u0625', '\uFEFA': '\u0644\u0625',
            '\uFEFB': '\u0644\u0627', '\uFEFC': '\u0644\u0627',
        }
        
        logger.info("✅ Arabic Processor v5.3 initialized (phrase-level reversal)")
    
    def process_text(
        self,
        text: str,
        pdf_metadata: Optional[Dict] = None,
        force: bool = False
    ) -> Dict:
        """Complete Arabic text processing"""
        if not text or not text.strip():
            return {'text': text, 'was_fixed': False, 'confidence': 1.0, 'method': 'skip_empty'}
        
        if not self._contains_arabic(text) and not force:
            return {'text': text, 'was_fixed': False, 'confidence': 1.0, 'method': 'skip_no_arabic'}
        
        try:
            fixed_text = self._complete_fix(text)
            return {'text': fixed_text, 'was_fixed': True, 'confidence': 0.98, 'method': 'phrase_reversal_v5.3'}
        except Exception as e:
            logger.warning(f"Processing failed: {e}, returning original text")
            return {'text': text, 'was_fixed': False, 'confidence': 0.0, 'method': 'error'}
    
    def _complete_fix(self, text: str) -> str:
        """
        Complete fix pipeline with two-pass reversal:
        1. Presentation Forms conversion
        2. NFKC normalization  
        3. Lam-Alef ligature expansion
        4. PASS 1: Full text reversal (fixes Arabic + word order)
        5. PASS 2: Fix English phrases (reverse entire phrases)
        6. Fix common issues
        7. Final cleanup
        """
        # Step 1: Presentation Forms conversion
        text = text.translate(self.presentation_forms_table)
        
        # Step 2: NFKC normalization
        text = unicodedata.normalize('NFKC', text)
        
        # Step 3: Lam-Alef ligature expansion
        for ligature, expansion in self.lam_alef_ligatures.items():
            if ligature in text:
                text = text.replace(ligature, expansion)
        
        # Step 4: PASS 1 - Full reversal (fixes Arabic text and word order)
        text = text[::-1]
        
        # Step 5: PASS 2 - Fix English phrases (reverse entire phrases)
        text = self._fix_english_phrases(text)
        
        # Step 6: Fix common issues
        text = text.replace('اإل', 'الإ').replace('االإ', 'الإ').replace('اإ', 'الإ')
        text = text.replace('إلي', 'إلى').replace('علي', 'على')
        text = re.sub(r'\bلا([\u0600-\u06FF])', r'ال\1', text)
        
        # Step 7: Final cleanup
        text = self.multi_space_pattern.sub(' ', text)
        
        return text.strip()
    
    def _fix_english_phrases(self, text: str) -> str:
        """
        Find English phrases and reverse them completely
        
        This reverses entire phrases (not just individual words)
        to fix word order in multi-word English expressions.
        
        Example:
        Input:  "الجھاز الھضمي tcarT evitsegiD eht fo noitazinagrO lacigolotsiH"
        Output: "الجھاز الھضمي Histological Organization of the Digestive Tract"
        
        Args:
            text: Text with reversed English phrases
            
        Returns:
            Text with English phrases in correct order
        """
        def reverse_phrase(match):
            """Reverse the entire matched English phrase"""
            phrase = match.group(0)
            # Reverse the entire phrase (fixes word order + letter order)
            return phrase[::-1]
        
        # Find all English phrases and reverse each one completely
        text = self.english_phrase_pattern.sub(reverse_phrase, text)
        
        return text
    
    def _contains_arabic(self, text: str) -> bool:
        """Fast Arabic detection"""
        if not text:
            return False
        return bool(self.arabic_pattern.search(text[:1000]))


# ============================================
# Global Singleton Instance
# ============================================

_processor: Optional[ArabicBiDiProcessor] = None


def get_arabic_bidi_processor() -> ArabicBiDiProcessor:
    """Get singleton instance"""
    global _processor
    if _processor is None:
        _processor = ArabicBiDiProcessor()
    return _processor
