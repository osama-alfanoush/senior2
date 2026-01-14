"""
Arabic Normalizer - Universal Statistical Detection
---------------------------------------------------
Detects reversed text by analyzing common Arabic stopwords (e.g., 'fi' vs 'yf').
Works for ANY PDF, regardless of encoding.
"""
import logging
import re
import unicodedata
from typing import Optional

logger = logging.getLogger(__name__)

class ArabicNormalizer:
    # 1. Standard Arabic Block
    REGEX_ARABIC_BLOCK = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]+')
    
    # 2. Known Broken Forms (Legacy check)
    REGEX_BROKEN_FORMS = re.compile(r'[\uFB50-\uFDFF\uFE70-\uFEFF]')

    # 3. Bracket Swapping Map (To fix parentheses direction)
    BRACKET_MAP = {
        '(': ')', ')': '(', '[': ']', ']': '[', '{': '}', '}': '{', 
        '<': '>', '>': '<', '«': '»', '»': '«'
    }

    # 4. STATISTICAL MARKERS (The General Fix)
    # We check if the "Reversed" version appears more often than the "Correct" version.
    DETECTION_PAIRS = [
        ('في', 'يف'),    # In
        ('على', 'ىلع'),  # On
        ('إلى', 'ىلإ'),  # To
        ('من', 'نم'),    # From
        ('أو', 'وأ'),    # Or
        ('أن', 'نأ'),    # That
        ('هذا', 'اذه')   # This
    ]

    MAX_SAFE_LINE_LENGTH = 3000

    def __init__(self, auto_fix: bool = True):
        self.auto_fix = auto_fix
        logger.info("✅ Arabic Normalizer (Universal Heuristics) Online")

    def is_arabic(self, text: str) -> bool:
        if not text: return False
        return bool(self.REGEX_ARABIC_BLOCK.search(text[:1000]))

    def is_visual_broken_text(self, text: str) -> bool:
        """
        Universal Detection Logic:
        Decides if text is reversed based on statistical frequency of stopwords.
        """
        if not text: return False
        
        # Take a representative sample (first 3000 chars is enough)
        sample = text[:3000]

        # Method A: Structural Check (Legacy)
        if self.REGEX_BROKEN_FORMS.search(sample):
            return True

        # Method B: Statistical Check (The General Fix)
        score_normal = 0
        score_reversed = 0
        
        for correct, reversed_word in self.DETECTION_PAIRS:
            # We pad with spaces to count whole words only
            score_normal += sample.count(f" {correct} ")
            score_reversed += sample.count(f" {reversed_word} ")
        
        # If reversed words appear more often (or exist exclusively), text is broken.
        if score_reversed > 0 and score_reversed >= score_normal:
            logger.warning(f"🔧 Detected Reversed Text via Stats: Reversed({score_reversed}) vs Normal({score_normal})")
            return True
            
        return False

    def repair_text(self, text: str) -> str:
        """Fixes reversed text line by line."""
        if not text: return ""
        try:
            lines = text.splitlines()
            repaired_lines = []
            for line in lines:
                if len(line) > self.MAX_SAFE_LINE_LENGTH:
                    repaired_lines.append(line)
                    continue
                repaired_lines.append(self._repair_line_safe(line))
            return "\n".join(repaired_lines)
        except Exception as e:
            logger.error(f"Repair Error: {e}")
            return text

    def _repair_line_safe(self, line: str) -> str:
        if not line.strip(): return line
        # Only target Arabic blocks to protect English numbers/words
        return self.REGEX_ARABIC_BLOCK.sub(self._fix_match_logic, line)

    def _fix_match_logic(self, match) -> str:
        try:
            chunk = match.group(0)
            
            # 1. Normalize (Convert shapes like ﯾ to ي)
            normalized = unicodedata.normalize('NFKC', chunk)
            
            # 2. Swap Brackets so (1) doesn't become )1(
            chars = list(normalized)
            for i, char in enumerate(chars):
                if char in self.BRACKET_MAP:
                    chars[i] = self.BRACKET_MAP[char]
            normalized = "".join(chars)

            # 3. Reverse the string
            return normalized[::-1] 
        except:
            return match.group(0)

    def normalize(self, text: str) -> str:
        if not text: return ""
        try:
            if self.auto_fix and self.is_arabic(text):
                # Smart Detection triggers here
                if self.is_visual_broken_text(text):
                    text = self.repair_text(text)
            
            # Standard cleanup
            text = text.replace('\u200b', '').replace('\ufeff', '')
            text = re.sub(r'\s+', ' ', text)
            return text.strip()
        except:
            return text

_normalizer: Optional[ArabicNormalizer] = None
def get_arabic_normalizer() -> ArabicNormalizer:
    global _normalizer
    if _normalizer is None: _normalizer = ArabicNormalizer()
    return _normalizer