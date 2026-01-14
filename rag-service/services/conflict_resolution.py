"""
Conflict Resolution Module
Detects and handles contradictory information in retrieved sources
"""
import logging
from typing import List, Dict, Optional, Tuple
import re

logger = logging.getLogger(__name__)


class ConflictResolver:
    """Detects and resolves conflicts in retrieved sources"""
    
    def __init__(self):
        # Contradiction patterns (Arabic + English)
        self.contradiction_keywords = {
            'ar': ['لكن', 'بينما', 'على عكس', 'خلاف', 'مختلف', 'لا', 'ليس', 'غير'],
            'en': ['but', 'however', 'while', 'unlike', 'different', 'not', 'no', 'never']
        }
        
        # Comparison patterns
        self.comparison_patterns = [
            r'(.+?)\s+(?:لكن|بينما|على عكس|خلاف|مختلف|but|however|while|unlike|different)\s+(.+?)',
            r'(?:لا|ليس|غير|not|no|never)\s+(.+?)\s+(?:لكن|but|however)\s+(.+?)'
        ]
    
    def detect_conflicts(self, chunks: List[Dict]) -> List[Dict]:
        """
        Detect conflicts/contradictions in retrieved chunks
        
        Args:
            chunks: List of retrieved chunks with chunk_text
        
        Returns:
            List of conflict dictionaries with:
            {
                'chunk_a': {...},
                'chunk_b': {...},
                'claim_a': str,
                'claim_b': str,
                'confidence': float
            }
        """
        if len(chunks) < 2:
            return []
        
        conflicts = []
        
        # Compare chunks pairwise
        for i, chunk_a in enumerate(chunks):
            for chunk_b in chunks[i+1:]:
                conflict = self._compare_chunks(chunk_a, chunk_b)
                if conflict:
                    conflicts.append(conflict)
        
        logger.info(f"Detected {len(conflicts)} potential conflicts")
        return conflicts
    
    def _compare_chunks(self, chunk_a: Dict, chunk_b: Dict) -> Optional[Dict]:
        """
        Compare two chunks for contradictions
        
        Returns conflict dict if contradiction found, None otherwise
        """
        text_a = chunk_a.get('chunk_text', '').lower()
        text_b = chunk_b.get('chunk_text', '').lower()
        
        # Check for contradiction keywords
        has_contradiction_keywords = False
        for lang_keywords in self.contradiction_keywords.values():
            if any(kw in text_a or kw in text_b for kw in lang_keywords):
                has_contradiction_keywords = True
                break
        
        if not has_contradiction_keywords:
            return None
        
        # Extract claims (simplified - in production use NLP)
        claim_a = self._extract_claim(text_a)
        claim_b = self._extract_claim(text_b)
        
        # Check if claims contradict
        if self._are_contradictory(claim_a, claim_b):
            return {
                'chunk_a': chunk_a,
                'chunk_b': chunk_b,
                'claim_a': claim_a,
                'claim_b': claim_b,
                'confidence': 0.7  # Simplified confidence score
            }
        
        return None
    
    def _extract_claim(self, text: str) -> str:
        """
        Extract main claim from text
        
        Simplified extraction - in production use NLP/LLM
        """
        # Remove common prefixes
        prefixes = ['يذكر', 'يقول', 'يقال', 'states', 'says', 'according to']
        for prefix in prefixes:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        
        # Take first sentence or first 100 chars
        sentences = re.split(r'[.!?]\s+', text)
        if sentences:
            claim = sentences[0]
        else:
            claim = text[:100]
        
        return claim.strip()
    
    def _are_contradictory(self, claim_a: str, claim_b: str) -> bool:
        """
        Check if two claims contradict each other
        
        Simplified check - in production use semantic similarity + negation detection
        """
        # Check for negation patterns
        negation_words = ['لا', 'ليس', 'غير', 'not', 'no', 'never', 'none']
        
        has_negation_a = any(word in claim_a for word in negation_words)
        has_negation_b = any(word in claim_b for word in negation_words)
        
        # If one has negation and other doesn't, might be contradictory
        if has_negation_a != has_negation_b:
            # Check if they're talking about same topic
            # Simple keyword overlap
            words_a = set(claim_a.split())
            words_b = set(claim_b.split())
            overlap = len(words_a & words_b)
            
            # If significant overlap and one negates, likely contradictory
            if overlap > 2:
                return True
        
        return False
    
    def format_conflict_note(self, conflicts: List[Dict]) -> str:
        """
        Format conflicts as a note for LLM prompt
        
        Args:
            conflicts: List of conflict dictionaries
        
        Returns:
            Formatted string to include in prompt
        """
        if not conflicts:
            return ""
        
        notes = ["\n⚠️ **ملاحظة مهمة: المصادر تحتوي على معلومات متناقضة:**"]
        
        for i, conflict in enumerate(conflicts[:3], 1):  # Limit to top 3 conflicts
            claim_a = conflict.get('claim_a', '')[:100]
            claim_b = conflict.get('claim_b', '')[:100]
            
            notes.append(
                f"\n{i}. **تعارض {i}:**\n"
                f"   - المصدر الأول: {claim_a}\n"
                f"   - المصدر الثاني: {claim_b}\n"
                f"   - يرجى الإشارة إلى هذا التعارض في إجابتك وشرح الاختلاف."
            )
        
        notes.append(
            "\n**تعليمات:** عند وجود تعارض، اذكر كلا الرأيين واشرح الفرق بينهما."
        )
        
        return "\n".join(notes)
    
    def resolve_conflicts(
        self,
        chunks: List[Dict],
        question: str
    ) -> Tuple[List[Dict], str]:
        """
        Detect and resolve conflicts in chunks
        
        Args:
            chunks: List of retrieved chunks
            question: User question
        
        Returns:
            Tuple of (filtered_chunks, conflict_note)
            conflict_note is empty string if no conflicts
        """
        conflicts = self.detect_conflicts(chunks)
        
        if not conflicts:
            return chunks, ""
        
        # Format conflict note for LLM
        conflict_note = self.format_conflict_note(conflicts)
        
        logger.warning(f"Found {len(conflicts)} conflicts in retrieved sources")
        
        # Optionally filter out low-confidence conflicting chunks
        # For now, keep all chunks but add note
        return chunks, conflict_note


# Global conflict resolver instance
conflict_resolver = ConflictResolver()

