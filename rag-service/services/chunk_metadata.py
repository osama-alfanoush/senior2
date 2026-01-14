from typing import Dict, List
import re

class ChunkMetadataEnhancer:
    """Add contextual metadata to chunks for better retrieval"""
    
    def enrich_chunk(self, chunk: Dict) -> Dict:
        """Add metadata signals for better ranking"""
        text = chunk["chunk_text"]
        
        # Add metadata signals
        chunk["metadata"] = {
            "has_question": self._contains_question(text),
            "has_definition": self._contains_definition(text),
            "has_code": self._contains_code(text),
            "language": self._detect_language(text),
            "importance_score": self._calculate_importance(text),
            "chunk_length": len(text),
            "entity_count": self._count_entities(text)
        }
        
        return chunk
    
    def _contains_question(self, text: str) -> bool:
        question_markers = ["ما هو", "ما هي", "كيف", "لماذا", "متى", "أين", "هل", "?"]
        return any(marker in text for marker in question_markers)
    
    def _contains_definition(self, text: str) -> bool:
        definition_patterns = ["هو عبارة عن", "تعرف بأنها", "يعني", "هي"]
        return any(pattern in text for pattern in definition_patterns)
    
    def _contains_code(self, text: str) -> bool:
        code_indicators = ["def ", "class ", "import ", "{", "}", "function"]
        return any(indicator in text for indicator in code_indicators)
    
    def _detect_language(self, text: str) -> str:
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
        total_chars = len(text.replace(" ", ""))
        return "arabic" if arabic_chars / max(total_chars, 1) > 0.5 else "mixed"
    
    def _calculate_importance(self, text: str) -> float:
        """Score chunk importance based on signals"""
        score = 0.5  # Base score
        
        if self._contains_definition(text):
            score += 0.3
        if self._contains_question(text):
            score += 0.1
        if len(text) > 200:  # Longer chunks often have more context
            score += 0.1
        
        return min(score, 1.0)
    
    def _count_entities(self, text: str) -> int:
        # Simple entity detection (can be enhanced with NER)
        entities = re.findall(r'\b[A-Z][a-z]+\b', text)
        return len(entities)
