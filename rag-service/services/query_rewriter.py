import httpx
from typing import List, Dict
import logging
from config import settings

logger = logging.getLogger(__name__)

class QueryRewriter:
    """Advanced query rewriting using multiple strategies"""
    
    def __init__(self):
        self.ollama_url = settings.ollama_url
        self.model = settings.ollama_model
        logger.info("✅ Query Rewriter initialized")
    
    def rewrite_query(self, question: str, strategy: str = "hyde") -> Dict:
        """
        Rewrite query using different strategies:
        - hyde: Generate hypothetical answer for better retrieval
        - step_back: Abstract to higher-level concept
        - multi_query: Generate query variations
        - decompose: Break into sub-questions
        """
        if strategy == "hyde":
            return self._hyde_rewrite(question)
        elif strategy == "step_back":
            return self._step_back_rewrite(question)
        elif strategy == "multi_query":
            return self._multi_query_rewrite(question)
        elif strategy == "decompose":
            return self._decompose_query(question)
        else:
            return {"original": question, "rewritten": [question]}
    
    def _hyde_rewrite(self, question: str) -> Dict:
        """
        HyDE: Generate hypothetical answer, then use it for retrieval
        This aligns query space with document space
        """
        prompt = f"""أنت خبير أكاديمي. اكتب إجابة افتراضية مفصلة ودقيقة لهذا السؤال كما لو كانت من محاضرة جامعية.

السؤال: {question}

الإجابة الافتراضية (3-4 جمل):"""

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.4, "num_predict": 200}
                    }
                )
                response.raise_for_status()
                
                hypothetical_answer = response.json()["response"].strip()
                
                logger.info(f"✅ HyDE: Generated hypothetical answer ({len(hypothetical_answer)} chars)")
                
                return {
                    "original": question,
                    "rewritten": [question, hypothetical_answer],
                    "strategy": "hyde",
                    "hypothetical_doc": hypothetical_answer
                }
        except Exception as e:
            logger.error(f"❌ HyDE rewrite failed: {e}")
            return {"original": question, "rewritten": [question]}
    
    def _step_back_rewrite(self, question: str) -> Dict:
        """
        Step-Back Prompting: Abstract to higher-level concept first
        Better for conceptual understanding
        """
        prompt = f"""أنت خبير في تحليل الأسئلة. اكتب سؤال أكثر عمومية وتجريداً يساعد في فهم السؤال الأصلي.

السؤال الأصلي: {question}

السؤال العام (سؤال واحد فقط):"""

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.3, "num_predict": 100}
                    }
                )
                response.raise_for_status()
                
                abstract_question = response.json()["response"].strip()
                
                logger.info(f"✅ Step-back: Generated abstract question")
                
                return {
                    "original": question,
                    "rewritten": [abstract_question, question],
                    "strategy": "step_back",
                    "abstract_question": abstract_question
                }
        except Exception as e:
            logger.error(f"❌ Step-back rewrite failed: {e}")
            return {"original": question, "rewritten": [question]}
    
    def _multi_query_rewrite(self, question: str) -> Dict:
        """Generate 3 diverse query variations with medical terminology awareness"""
        prompt = f"""أنت خبير في إعادة صياغة الأسئلة الطبية والعلمية. اكتب 3 صيغ مختلفة للسؤال التالي. كل صيغة يجب أن تغطي جانب مختلف من السؤال.

⚠️ مهم جداً: إذا كان السؤال يحتوي على اختصارات إنجليزية (مثل AMAG, EMAG, NAFLD)، قم بتحويلها إلى المصطلحات العربية في بعض الصيغ:
- AMAG → "التهاب المعدة المناعي الذاتي" أو "النمط A"
- EMAG → "التهاب المعدة البيئي" أو "النمط B" أو "المرتبط بالملوية البوابية"
- NAFLD → "تشمع الكبد غير الكحولي"

السؤال: {question}

اكتب 3 صيغ مختلفة، كل صيغة في سطر منفصل. استخدم المصطلحات العربية والاختصارات الإنجليزية في صيغ مختلفة:"""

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
                queries = [question] + queries[:3]
                
                logger.info(f"✅ Multi-query: Generated {len(queries)} variations")
                
                return {
                    "original": question,
                    "rewritten": queries,
                    "strategy": "multi_query"
                }
        except Exception as e:
            logger.error(f"❌ Multi-query rewrite failed: {e}")
            return {"original": question, "rewritten": [question]}
    
    def _decompose_query(self, question: str) -> Dict:
        """Decompose complex question into sub-questions"""
        prompt = f"""أنت خبير في تحليل الأسئلة المعقدة. إذا كان السؤال معقداً، قسّمه إلى أسئلة فرعية بسيطة. إذا كان بسيطاً، ارجع السؤال نفسه.

السؤال: {question}

الأسئلة الفرعية (سؤال واحد في كل سطر):"""

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.3, "num_predict": 250}
                    }
                )
                response.raise_for_status()
                
                result = response.json()["response"]
                sub_questions = [q.strip() for q in result.split("\n") if q.strip() and len(q.strip()) > 5]
                
                if not sub_questions:
                    sub_questions = [question]
                
                logger.info(f"✅ Decompose: Generated {len(sub_questions)} sub-questions")
                
                return {
                    "original": question,
                    "rewritten": sub_questions,
                    "strategy": "decompose",
                    "sub_questions": sub_questions
                }
        except Exception as e:
            logger.error(f"❌ Decompose failed: {e}")
            return {"original": question, "rewritten": [question]}
