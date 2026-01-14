"""
General Comparison Query Handler
Detects and optimizes retrieval for comparison/differential questions
Works across any domain and language
"""

from typing import List, Dict, Tuple, Optional
import re
import logging

logger = logging.getLogger(__name__)


class ComparisonQueryHandler:
    """
    Handles comparison and differential questions generically
    Works for any domain: medical, technical, business, etc.
    """
    
    # Multi-language comparison keywords
    COMPARISON_KEYWORDS = {
        'en': [
            'difference', 'compare', 'comparison', 'distinguish', 
            'differentiate', 'contrast', 'vs', 'versus', 'between',
            'differ', 'how do', 'what is the difference'
        ],
        'ar': [
            'الفرق', 'التمييز', 'المقارنة', 'الاختلاف', 'التفريق',
            'الفروقات', 'مقابل', 'بين', 'يختلف', 'كيف يمكن التمييز'
        ],
        'de': [
            'unterschied', 'vergleich', 'unterscheiden', 'gegenüberstellung',
            'differenz', 'versus', 'zwischen'
        ],
        'fr': [
            'différence', 'comparaison', 'distinguer', 'contraste',
            'versus', 'entre', 'différencier'
        ]
    }
    
    # Domain-specific differential terms (can be extended)
    DIFFERENTIAL_TERMS = {
        'medical': {
            'en': ['differential diagnosis', 'clinical features', 'diagnostic criteria'],
            'ar': ['التشخيص التفريقي', 'المظاهر السريرية', 'المعايير التشخيصية']
        },
        'technical': {
            'en': ['key differences', 'comparison table', 'pros and cons'],
            'ar': ['الفروقات الرئيسية', 'جدول مقارنة', 'المزايا والعيوب']
        },
        'general': {
            'en': ['comparison', 'difference between', 'characteristics'],
            'ar': ['المقارنة', 'الفرق بين', 'الخصائص']
        }
    }
    
    def __init__(self, domain: str = 'general'):
        """
        Initialize handler
        
        Args:
            domain: 'medical', 'technical', 'general', etc.
        """
        self.domain = domain
        logger.info(f"✅ ComparisonQueryHandler initialized (domain: {domain})")
    
    def is_comparison_question(self, question: str) -> bool:
        """
        Detect if question is asking for comparison/differentiation
        Works across multiple languages
        
        Args:
            question: User's question
            
        Returns:
            True if comparison question
        """
        question_lower = question.lower()
        
        # Check all language keywords
        for lang, keywords in self.COMPARISON_KEYWORDS.items():
            if any(keyword in question_lower for keyword in keywords):
                return True
        
        return False
    
    def extract_entities(self, question: str) -> Optional[Tuple[str, str]]:
        """
        Extract two entities being compared from question
        Works for multiple languages
        
        Args:
            question: User's question
            
        Returns:
            Tuple of (entity1, entity2) or None
        """
        # Pattern 1: "A vs B" or "A versus B"
        patterns = [
            # English patterns
            r'(\w+(?:\s+\w+){0,5})\s+(?:vs\.?|versus)\s+(\w+(?:\s+\w+){0,5})',
            r'difference\s+between\s+(\w+(?:\s+\w+){0,5})\s+and\s+(\w+(?:\s+\w+){0,5})',
            r'compare\s+(\w+(?:\s+\w+){0,5})\s+and\s+(\w+(?:\s+\w+){0,5})',
            r'(\w+(?:\s+\w+){0,5})\s+and\s+(\w+(?:\s+\w+){0,5})\s+difference',
            
            # Arabic patterns
            r'الفرق\s+بين\s+([\u0600-\u06FF\s\w()]+?)\s+و\s+([\u0600-\u06FF\s\w()]+)',
            r'قارن\s+بين\s+([\u0600-\u06FF\s\w()]+?)\s+و\s+([\u0600-\u06FF\s\w()]+)',
            r'التمييز\s+بين\s+([\u0600-\u06FF\s\w()]+?)\s+و\s+([\u0600-\u06FF\s\w()]+)',
            r'([\u0600-\u06FF\s\w()]+?)\s+مقابل\s+([\u0600-\u06FF\s\w()]+)',
            r'([\u0600-\u06FF\s\w()]+?)\s+و\s+([\u0600-\u06FF\s\w()]+?)\s+الفرق',
            
            # German patterns
            r'unterschied\s+zwischen\s+(\w+(?:\s+\w+){0,5})\s+und\s+(\w+(?:\s+\w+){0,5})',
            r'vergleich\s+(\w+(?:\s+\w+){0,5})\s+und\s+(\w+(?:\s+\w+){0,5})',
            
            # French patterns
            r'différence\s+entre\s+(\w+(?:\s+\w+){0,5})\s+et\s+(\w+(?:\s+\w+){0,5})',
            r'comparaison\s+(\w+(?:\s+\w+){0,5})\s+et\s+(\w+(?:\s+\w+){0,5})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, question, re.IGNORECASE | re.UNICODE)
            if match:
                entity1 = match.group(1).strip()
                entity2 = match.group(2).strip()
                
                # Clean up common stopwords
                stopwords = {
                    'en': ['the', 'a', 'an'],
                    'ar': ['ال', 'في', 'من', 'على'],
                    'de': ['der', 'die', 'das', 'ein', 'eine'],
                    'fr': ['le', 'la', 'les', 'un', 'une']
                }
                
                # Detect language and clean
                lang = self.detect_language(entity1)
                if lang in stopwords:
                    for stopword in stopwords[lang]:
                        entity1 = re.sub(rf'\b{stopword}\b', '', entity1, flags=re.IGNORECASE).strip()
                        entity2 = re.sub(rf'\b{stopword}\b', '', entity2, flags=re.IGNORECASE).strip()
                
                # Remove trailing punctuation
                entity1 = re.sub(r'[؟?.,;:!]+$', '', entity1).strip()
                entity2 = re.sub(r'[؟?.,;:!]+$', '', entity2).strip()
                
                if entity1 and entity2 and len(entity1) > 2 and len(entity2) > 2:
                    return (entity1, entity2)
        
        return None
    
    def detect_language(self, text: str) -> str:
        """
        Simple language detection
        
        Args:
            text: Text to analyze
            
        Returns:
            Language code ('en', 'ar', 'de', 'fr', etc.)
        """
        # Arabic unicode range
        if re.search(r'[\u0600-\u06FF]', text):
            return 'ar'
        
        # German umlauts
        if re.search(r'[äöüßÄÖÜ]', text):
            return 'de'
        
        # French accents
        if re.search(r'[àâäéèêëïîôùûü]', text):
            return 'fr'
        
        # Default to English
        return 'en'
    
    def generate_comparison_queries(
        self, 
        question: str, 
        max_queries: int = 5
    ) -> List[str]:
        """
        Generate optimized queries for comparison questions
        
        Args:
            question: Original question
            max_queries: Maximum number of queries to generate
            
        Returns:
            List of query variations
        """
        if not self.is_comparison_question(question):
            return [question]
        
        lang = self.detect_language(question)
        entities = self.extract_entities(question)
        
        queries = [question]  # Always include original
        
        logger.info(f"   🔍 Detected comparison question (language: {lang})")
        if entities:
            logger.info(f"   📊 Entities: '{entities[0]}' vs '{entities[1]}'")
        
        # Get domain-specific terms
        differential_terms = self.DIFFERENTIAL_TERMS.get(self.domain, {}).get(lang, [])
        if not differential_terms:
            # Fallback to general terms
            differential_terms = self.DIFFERENTIAL_TERMS['general'].get(lang, [])
        
        # Generate variations with domain terms
        for term in differential_terms[:2]:  # Limit to 2 terms
            queries.append(f"{term} {question}")
        
        # If entities extracted, generate focused queries
        if entities:
            entity1, entity2 = entities
            
            if lang == 'ar':
                queries.append(f"الفرق بين {entity1} و {entity2}")
                queries.append(f"جدول مقارنة {entity1} {entity2}")
                queries.append(f"{entity1} مقابل {entity2}")
                queries.append(f"التمييز بين {entity1} و {entity2}")
            elif lang == 'en':
                queries.append(f"difference between {entity1} and {entity2}")
                queries.append(f"comparison table {entity1} {entity2}")
                queries.append(f"{entity1} versus {entity2}")
                queries.append(f"how to distinguish {entity1} and {entity2}")
            elif lang == 'de':
                queries.append(f"Unterschied zwischen {entity1} und {entity2}")
                queries.append(f"Vergleich {entity1} {entity2}")
            elif lang == 'fr':
                queries.append(f"différence entre {entity1} et {entity2}")
                queries.append(f"comparaison {entity1} {entity2}")
        
        # Remove duplicates while preserving order
        seen = set()
        unique_queries = []
        for q in queries:
            q_normalized = q.lower().strip()
            if q_normalized not in seen and len(q.strip()) > 5:
                seen.add(q_normalized)
                unique_queries.append(q)
        
        return unique_queries[:max_queries]
    
    def boost_comparison_chunks(
        self, 
        contexts: List[Dict], 
        boost_factor: float = 0.15
    ) -> List[Dict]:
        """
        Boost relevance of chunks that contain comparison/differential content
        
        Args:
            contexts: Retrieved contexts
            boost_factor: Score boost per matched keyword (0.0-1.0)
            
        Returns:
            Contexts with boosted scores
        """
        # Collect all comparison keywords from all languages
        all_keywords = []
        for keywords in self.COMPARISON_KEYWORDS.values():
            all_keywords.extend(keywords)
        
        # Add domain-specific terms
        for domain_terms in self.DIFFERENTIAL_TERMS.values():
            for lang_terms in domain_terms.values():
                all_keywords.extend(lang_terms)
        
        # Additional generic comparison indicators
        comparison_indicators = [
            'table', 'جدول', 'tabelle', 'tableau',  # Table
            'comparison', 'مقارنة', 'vergleich', 'comparaison',  # Comparison
            'feature', 'خاصية', 'merkmal', 'caractéristique',  # Feature
            'criteria', 'معيار', 'kriterium', 'critère',  # Criteria
            'versus', 'مقابل', 'gegenüber', 'contre',  # Versus
            'different', 'مختلف', 'unterschiedlich', 'différent',  # Different
        ]
        all_keywords.extend(comparison_indicators)
        
        boosted_count = 0
        
        for ctx in contexts:
            text = ctx.get('chunk_text', '').lower()
            original_score = ctx.get('score', ctx.get('final_score', 0.5))
            
            # Count keyword matches
            matches = sum(1 for kw in all_keywords if kw.lower() in text)
            
            if matches > 0:
                # Apply boost (max 0.3 total boost)
                boost = min(matches * boost_factor, 0.3)
                new_score = min(original_score + boost, 1.0)
                ctx['score'] = new_score
                ctx['final_score'] = new_score
                ctx['boosted'] = True
                ctx['boost_reason'] = f'comparison_content_{matches}_matches'
                boosted_count += 1
        
        if boosted_count > 0:
            logger.info(f"   ⬆️  Boosted {boosted_count} comparison-related chunks")
            # Re-sort by score
            contexts.sort(key=lambda x: x.get('score', x.get('final_score', 0)), reverse=True)
        
        return contexts

