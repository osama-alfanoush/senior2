import httpx
from typing import Dict, List
import logging
from config import settings

logger = logging.getLogger(__name__)

class SelfRAG:
    """Self-reflective RAG with answer validation and correction"""
    
    def __init__(self):
        self.ollama_url = settings.ollama_url
        self.model = settings.ollama_model
    
    def validate_answer(self, question: str, answer: str, sources: List[Dict]) -> Dict:
        """
        Self-reflection: Check if answer is supported by sources
        Returns: relevance, support, usefulness scores
        """
        context_text = "\n".join([s["chunk_text"] for s in sources[:3]])
        
        prompt = f"""قيّم الإجابة التالية من ثلاث جوانب (أعطِ نقطة من 5 لكل جانب):

السؤال: {question}

المصادر المتاحة:
{context_text[:1000]}

الإجابة المقترحة:
{answer}

قيّم:
1. الصلة (Relevance): هل الإجابة تجيب على السؤال مباشرة؟ (1-5)
2. الدعم (Support): هل الإجابة مدعومة بالمصادر المتاحة؟ (1-5)
3. الفائدة (Usefulness): هل الإجابة مفيدة وواضحة للطالب؟ (1-5)

أجب بصيغة: "الصلة: X، الدعم: Y، الفائدة: Z" فقط:"""

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.1, "num_predict": 50}
                    }
                )
                response.raise_for_status()
                
                result = response.json()["response"]
                scores = self._parse_scores(result)
                
                logger.info(f"✅ Self-RAG validation: {scores}")
                
                return {
                    "scores": scores,
                    "needs_correction": scores["support"] < 3 or scores["relevance"] < 3,
                    "quality": "good" if min(scores.values()) >= 3 else "needs_improvement"
                }
        
        except Exception as e:
            logger.error(f"❌ Self-RAG validation failed: {e}")
            return {"scores": {"relevance": 3, "support": 3, "usefulness": 3}, "needs_correction": False}
    
    def _parse_scores(self, text: str) -> Dict:
        """Parse scores from LLM response"""
        import re
        scores = {"relevance": 3, "support": 3, "usefulness": 3}
        
        relevance = re.search(r'الصلة[:\s]+(\d)', text)
        support = re.search(r'الدعم[:\s]+(\d)', text)
        usefulness = re.search(r'الفائدة[:\s]+(\d)', text)
        
        if relevance:
            scores["relevance"] = int(relevance.group(1))
        if support:
            scores["support"] = int(support.group(1))
        if usefulness:
            scores["usefulness"] = int(usefulness.group(1))
        
        return scores
    
    def correct_answer(self, question: str, answer: str, sources: List[Dict]) -> str:
        """Correct answer if validation fails"""
        context_text = "\n".join([f"[مصدر {i+1}]: {s['chunk_text']}" for i, s in enumerate(sources)])
        
        prompt = f"""الإجابة السابقة لم تكن مدعومة جيداً بالمصادر. أعد كتابة إجابة أفضل تكون:
1. مدعومة بالكامل من المصادر
2. تجيب مباشرة على السؤال
3. واضحة ومفيدة

المصادر:
{context_text}

السؤال: {question}

الإجابة المحسّنة:"""

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.2, "num_predict": 600}
                    }
                )
                response.raise_for_status()
                
                corrected = response.json()["response"].strip()
                logger.info("✅ Answer corrected by Self-RAG")
                return corrected
        
        except Exception as e:
            logger.error(f"❌ Answer correction failed: {e}")
            return answer
