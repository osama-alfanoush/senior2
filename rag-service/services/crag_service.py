"""
CRAG (Corrective RAG) Service
Evaluates retrieval quality and performs corrective search when needed
"""
import httpx
from typing import Dict, List, Optional
import logging
from config import settings

logger = logging.getLogger(__name__)

class CRAGService:
    """Corrective RAG - evaluates and improves retrieval quality"""
    
    def __init__(self):
        self.ollama_url = settings.ollama_url
        self.model = settings.ollama_model
        self.quality_threshold = 0.6  # Minimum quality score to accept results
        logger.info("✅ CRAG Service initialized")
    
    def evaluate_retrieval_quality(
        self, 
        question: str, 
        retrieved_docs: List[Dict],
        top_k: int = 20,
        is_comparison: bool = False
    ) -> Dict:
        """
        Evaluate quality of retrieved documents
        
        Args:
            question: User question
            retrieved_docs: Retrieved documents
            top_k: Number of top docs to evaluate
            is_comparison: Whether this is a comparison question (stricter threshold)
        
        Returns:
            Dict with 'quality_score', 'is_sufficient', 'recommendation'
        """
        if not retrieved_docs:
            return {
                "quality_score": 0.0,
                "is_sufficient": False,
                "recommendation": "no_results",
                "issues": ["No documents retrieved"]
            }
        
        # ✅ Use stricter threshold for comparison questions
        threshold = 0.5 if is_comparison else self.quality_threshold  # 0.5 for comparison, 0.6 for others
        
        # Take top documents for evaluation
        top_docs = retrieved_docs[:top_k]
        
        # Calculate quality metrics
        avg_score = sum(d.get("score", 0) for d in top_docs) / len(top_docs)
        max_score = max((d.get("score", 0) for d in top_docs), default=0)
        
        # Check text quality and relevance
        relevance_scores = []
        for doc in top_docs:
            doc_text = doc.get("chunk_text", "")
            relevance = self._assess_relevance(question, doc_text)
            relevance_scores.append(relevance)
        
        avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0
        
        # Combined quality score
        quality_score = (avg_score * 0.4) + (max_score * 0.2) + (avg_relevance * 0.4)
        
        # Determine if sufficient (stricter for comparison questions)
        is_sufficient = quality_score >= threshold
        
        # Generate recommendation
        issues = []
        if avg_score < 0.5:
            issues.append("Low similarity scores")
        if avg_relevance < 0.5:
            issues.append("Low relevance to question")
        if len(retrieved_docs) < 3:
            issues.append("Insufficient number of results")
        
        recommendation = "proceed" if is_sufficient else "corrective_search"
        
        logger.info(f"✅ CRAG evaluation: quality={quality_score:.3f}, sufficient={is_sufficient}")
        
        return {
            "quality_score": quality_score,
            "is_sufficient": is_sufficient,
            "recommendation": recommendation,
            "avg_similarity": avg_score,
            "max_similarity": max_score,
            "avg_relevance": avg_relevance,
            "issues": issues,
            "doc_count": len(retrieved_docs)
        }
    
    def _assess_relevance(self, question: str, doc_text: str) -> float:
        """Simple relevance assessment using keyword overlap"""
        import re
        
        # Normalize Arabic
        def normalize_arabic(text: str) -> str:
            text = re.sub(r'[\u064B-\u065F\u0670]', '', text)  # Remove diacritics
            text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
            return text.lower().strip()
        
        q_norm = normalize_arabic(question)
        d_norm = normalize_arabic(doc_text)
        
        # Extract meaningful words
        q_words = set(re.findall(r'[\w\u0600-\u06FF]{3,}', q_norm))
        d_words = set(re.findall(r'[\w\u0600-\u06FF]{3,}', d_norm))
        
        if not q_words:
            return 0.0
        
        # Calculate overlap
        overlap = len(q_words & d_words)
        relevance = overlap / len(q_words)
        
        return min(relevance, 1.0)
    
    def generate_corrective_query(self, question: str, evaluation: Dict) -> str:
        """Generate improved query for corrective search"""
        issues = evaluation.get("issues", [])
        
        if "Low relevance" in str(issues):
            # Try to extract key terms and create more specific query
            prompt = f"""السؤال الأصلي لم يعطِ نتائج جيدة. أعد صياغته ليصبح أكثر تحديداً ودقة.

السؤال الأصلي: {question}

المشاكل: {', '.join(issues)}

أعد كتابة السؤال بطريقة أكثر تحديداً تركز على الكلمات المفتاحية المهمة.
السؤال المحسّن:"""
        else:
            # Expand query with synonyms
            prompt = f"""السؤال الأصلي لم يعطِ نتائج كافية. وسّع السؤال بمصطلحات مترادفة.

السؤال الأصلي: {question}

السؤال الموسع:"""
        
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
                corrected_query = response.json()["response"].strip()
                logger.info(f"✅ CRAG: Generated corrective query")
                return corrected_query
        except Exception as e:
            logger.error(f"❌ CRAG corrective query generation failed: {e}")
            return question  # Fallback to original
    
    def should_perform_corrective_search(self, evaluation: Dict, is_comparison: bool = False) -> bool:
        """Determine if corrective search is needed"""
        return not evaluation.get("is_sufficient", False)

