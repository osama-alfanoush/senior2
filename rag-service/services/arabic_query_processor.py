"""
Arabic Query Processor
Arabic-specific query enhancements (stemming, diacritics removal, synonym expansion)
"""

import re
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class ArabicQueryProcessor:
    """Arabic-specific query enhancements"""
    
    def __init__(self):
        # Arabic diacritics pattern
        self.arabic_diacritics = re.compile(r'[\u064B-\u065F\u0670]')
        
        # Common Arabic stop words
        self.stop_words = {
            'في', 'من', 'إلى', 'على', 'عن', 'هذا', 'ذلك', 'التي', 'الذي',
            'هل', 'ما', 'ماذا', 'كيف', 'لماذا', 'أين', 'متى', 'هذه',
            'كان', 'كانت', 'يكون', 'تكون', 'هو', 'هي', 'هم', 'هن',
            'ال', 'و', 'أو', 'لكن', 'إن', 'إذا', 'لأن', 'بين', 'مع'
        }
        
        # Arabic synonyms for common tech/medical terms
        self.synonyms = {
            'التعلم الآلي': ['machine learning', 'تعلم الآلة', 'ML', 'التعلم الالي'],
            'الذكاء الاصطناعي': ['artificial intelligence', 'AI', 'الذكاء الصناعي', 'الذكاء الاصطناعي'],
            'الشبكات العصبية': ['neural networks', 'الشبكة العصبية', 'NN', 'الشبكات العصبيه'],
            'التعلم العميق': ['deep learning', 'DL', 'التعلم المعمق', 'التعلم العميق'],
            'الرؤية الحاسوبية': ['computer vision', 'CV', 'الرؤية الحاسوبيه', 'الرؤية الحاسوبية'],
            'معالجة اللغة الطبيعية': ['NLP', 'natural language processing', 'معالجة اللغه الطبيعية'],
            'البيانات الضخمة': ['big data', 'البيانات الضخمه', 'bigdata'],
            'التعلم المعزز': ['reinforcement learning', 'RL', 'التعلم المعزز'],
            # Medical terms
            'التهاب': ['inflammation', 'التهابات'],
            'السرطان': ['cancer', 'tumor', 'ورم', 'أورام'],
            'القلب': ['heart', 'cardiac', 'قلبي'],
            'الرئة': ['lung', 'pulmonary', 'رئوي'],
        }
        
        logger.info("✅ ArabicQueryProcessor initialized")
    
    def process_arabic_query(self, query: str) -> Dict:
        """
        Enhanced Arabic query processing
        
        Args:
            query: Original query string
        
        Returns:
            {
                'original': original query,
                'normalized': diacritics removed,
                'expanded': with synonyms,
                'keywords': important terms only,
                'is_arabic': whether query is Arabic
            }
        """
        if not query or not query.strip():
            return {
                'original': query,
                'normalized': query,
                'expanded': query,
                'keywords': query,
                'is_arabic': False
            }
        
        is_arabic = self._is_arabic(query)
        
        if not is_arabic:
            # Not Arabic, return as-is
            return {
                'original': query,
                'normalized': query,
                'expanded': query,
                'keywords': query,
                'is_arabic': False
            }
        
        # 1. Remove diacritics
        normalized = self.arabic_diacritics.sub('', query)
        
        # 2. Expand with synonyms
        expanded_terms = [normalized]
        for term, synonyms in self.synonyms.items():
            if term in normalized:
                expanded_terms.extend(synonyms)
                logger.debug(f"   🔤 Expanded '{term}' with synonyms: {synonyms[:2]}")
        
        expanded = ' '.join(expanded_terms)
        
        # 3. Extract keywords (remove stop words)
        words = normalized.split()
        keywords = [w for w in words if w not in self.stop_words and len(w) > 2]
        
        result = {
            'original': query,
            'normalized': normalized,
            'expanded': expanded,
            'keywords': ' '.join(keywords),
            'is_arabic': True
        }
        
        logger.debug(f"   🔤 Arabic query processed: {len(query)} → {len(normalized)} chars, {len(keywords)} keywords")
        
        return result
    
    def _is_arabic(self, text: str) -> bool:
        """
        Check if text is primarily Arabic
        
        Args:
            text: Text to check
        
        Returns:
            True if text is primarily Arabic
        """
        if not text:
            return False
        
        # Count Arabic characters
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
        total_chars = len(re.findall(r'\S', text))  # Non-whitespace chars
        
        if total_chars == 0:
            return False
        
        # Consider Arabic if >30% of characters are Arabic
        return arabic_chars > total_chars * 0.3
    
    def get_search_query(self, processed: Dict) -> str:
        """
        Get the best query to use for search
        
        Args:
            processed: Processed query dict
        
        Returns:
            Query string to use for search
        """
        # Use expanded query if available and different, otherwise use normalized
        if processed.get('expanded') and processed['expanded'] != processed['normalized']:
            return processed['expanded']
        return processed.get('normalized', processed.get('original', ''))

