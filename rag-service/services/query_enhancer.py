import httpx
from typing import List
import logging
from config import settings

logger = logging.getLogger(__name__)

class QueryEnhancer:
    """Enhance queries with expansion, translation, and multi-query generation"""
    
    def __init__(self):
        self.ollama_url = settings.ollama_url
        self.model = settings.ollama_model
    
    def enhance_query(self, query: str, strategy: str = "multi") -> List[str]:
        """
        Generate multiple query variations for better retrieval
        Strategies: multi, expansion, translation
        """
        if strategy == "multi":
            return self._multi_query_generation(query)
        elif strategy == "expansion":
            return self._query_expansion(query)
        else:
            return [query]
    
    def _multi_query_generation(self, query: str) -> List[str]:
        """Generate 3 variations of the query using LLM"""
        prompt = f"""أنت خبير في إعادة صياغة الأسئلة. قم بإنشاء 3 صيغ مختلفة للسؤال التالي للحصول على نتائج بحث أفضل.

السؤال الأصلي: {query}

قم بكتابة 3 صيغ فقط، كل صيغة في سطر منفصل، بدون ترقيم أو تعليقات:"""

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.7, "num_predict": 200}
                    }
                )
                response.raise_for_status()
                
                result = response.json()["response"]
                queries = [q.strip() for q in result.split("\n") if q.strip() and len(q.strip()) > 5]
                queries = [query] + queries[:3]  # Original + 3 variations
                
                logger.info(f"✅ Generated {len(queries)} query variations")
                return queries
        except Exception as e:
            logger.error(f"❌ Query generation failed: {e}")
            return [query]
    
    def _query_expansion(self, query: str) -> List[str]:
        """Add related terms and synonyms"""
        # Simple keyword expansion (can be enhanced with word2vec/embeddings)
        expansions = {
            "الرؤية الحاسوبية": ["computer vision", "معالجة الصور", "تحليل الصور"],
            "الذكاء الاصطناعي": ["AI", "machine learning", "التعلم الآلي"],
            "البرمجة": ["programming", "coding", "تطوير البرمجيات"]
        }
        
        expanded = [query]
        for term, synonyms in expansions.items():
            if term in query:
                for syn in synonyms:
                    expanded.append(query.replace(term, syn))
        
        return expanded[:4]
