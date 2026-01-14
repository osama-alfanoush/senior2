import httpx
from typing import List, Dict
import logging
from config import settings
import re


logger = logging.getLogger(__name__)


class QueryExpansionService:
    """Universal query expansion for better retrieval recall - works for any domain"""
    
    def __init__(self):
        self.ollama_url = settings.ollama_url
        self.model = settings.ollama_model
        logger.info(f"✅ Query Expansion Service initialized with {self.model}")
    
    def expand_query(self, query: str, max_expansions: int = 3) -> List[str]:
        """
        Expand query with synonyms and variations to improve retrieval.
        Works for ANY domain (medical, engineering, law, etc.)
        
        Args:
            query: Original query string
            max_expansions: Maximum number of expanded queries (default: 3)
        
        Returns:
            List of queries including original and expansions
        """
        if not query or len(query.strip()) < 3:
            return [query]
        
        try:
            logger.info(f"   🔄 Expanding query: {query[:60]}...")
            
            # Generate LLM-based expansions (domain-agnostic)
            expansions = self._generate_expansions(query, max_expansions=max_expansions)
            
            # Combine original + expansions
            all_queries = [query] + expansions
            
            # Remove duplicates while preserving order
            seen = set()
            unique_queries = []
            for q in all_queries:
                q_normalized = self._normalize_text(q).strip().lower()
                if q_normalized not in seen and len(q.strip()) > 5:
                    seen.add(q_normalized)
                    unique_queries.append(q)
            
            # Limit to max
            final_queries = unique_queries[:max_expansions + 1]  # +1 for original
            
            logger.info(f"   ✅ Expanded to {len(final_queries)} queries:")
            for i, q in enumerate(final_queries, 1):
                logger.info(f"      {i}. {q[:70]}...")
            
            return final_queries
        
        except Exception as e:
            logger.error(f"❌ Query expansion failed: {e}")
            return [query]  # Fallback to original
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for comparison (works for Arabic and English)"""
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Arabic normalization
        text = re.sub(r'[\u064B-\u065F\u0670]', '', text)  # Remove diacritics
        text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')  # Normalize Alef
        text = text.replace('ى', 'ي')  # Normalize Ya
        text = text.replace('ة', 'ه')  # Normalize Ta Marbuta
        
        return text.strip()
    
    def _generate_expansions(self, query: str, max_expansions: int) -> List[str]:
        """Generate universal query expansions using LLM"""
        
        # Detect language
        has_arabic = bool(re.search(r'[\u0600-\u06FF]', query))
        
        if has_arabic:
            prompt = f"""أنت خبير في تحسين استرجاع المعلومات باللغة العربية.
مهمتك: إنشاء {max_expansions} صيغ بديلة للسؤال التالي لتحسين استرجاع المعلومات.

السؤال الأصلي: {query}

⚠️ قواعد:
1. استخدم مرادفات ومصطلحات بديلة
2. أعد صياغة السؤال بطرق مختلفة
3. إذا كان السؤال يحتوي على مصطلحات تقنية، أضف المصطلح الإنجليزي
4. احتفظ بالمعنى الأساسي
5. اكتب كل صيغة في سطر منفصل فقط
6. لا تضف أي نص إضافي

الصيغ البديلة:"""
        else:
            prompt = f"""You are an expert in information retrieval optimization.
Task: Generate {max_expansions} alternative phrasings of the following question to improve information retrieval.

Original question: {query}

Rules:
1. Use synonyms and alternative terminology
2. Rephrase in different ways
3. Keep the core meaning
4. One alternative per line
5. No extra text

Alternative phrasings:"""
        
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.7,
                            "num_predict": 200
                        }
                    }
                )
                response.raise_for_status()
                
                result = response.json()["response"]
                
                # Extract expansions
                expansions = []
                for line in result.split("\n"):
                    line = line.strip()
                    # Remove list markers
                    line = re.sub(r'^[\d\-•\.\)]+[\s:]*', '', line)
                    line = line.strip()
                    
                    # Validate
                    if (line and 
                        len(line) > 5 and 
                        not line.startswith(("السؤال", "القواعد", "الصيغ", "Original", "Rules", "Alternative"))):
                        expansions.append(line)
                
                return expansions[:max_expansions]
        
        except Exception as e:
            logger.error(f"❌ LLM expansion failed: {e}")
            return []
