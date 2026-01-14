from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

class MultiStepReasoning:
    """Chain-of-thought reasoning for complex queries"""
    
    def __init__(self, rag_service):
        self.rag_service = rag_service
    
    def reason_multi_step(self, question: str, course_id: int, max_steps: int = 3) -> Dict:
        """
        Multi-hop reasoning:
        1. Answer sub-question 1
        2. Use answer 1 to refine sub-question 2
        3. Synthesize final answer
        """
        logger.info(f"🧠 Starting multi-step reasoning: {question}")
        
        # Step 1: Check if question requires multi-step
        if not self._requires_multi_step(question):
            logger.info("Simple question - using direct retrieval")
            return self.rag_service.query(question, course_id)
        
        # Step 2: Decompose into sub-questions
        sub_questions = self._decompose(question)
        logger.info(f"📝 Decomposed into {len(sub_questions)} sub-questions")
        
        # Step 3: Answer each sub-question progressively
        accumulated_context = []
        intermediate_answers = []
        
        for i, sub_q in enumerate(sub_questions[:max_steps], 1):
            logger.info(f"🔍 Step {i}/{len(sub_questions)}: {sub_q}")
            
            result = self.rag_service.query(sub_q, course_id, top_k=3)
            
            intermediate_answers.append({
                "question": sub_q,
                "answer": result["answer"],
                "sources": result["sources"]
            })
            
            accumulated_context.extend(result["sources"])
        
        # Step 4: Synthesize final answer from all steps
        final_answer = self._synthesize_answer(
            question, 
            intermediate_answers, 
            accumulated_context
        )
        
        return {
            "answer": final_answer,
            "reasoning_steps": intermediate_answers,
            "sources": accumulated_context[:5],
            "multi_step": True
        }
    
    def _requires_multi_step(self, question: str) -> bool:
        """Check if question needs multi-step reasoning"""
        multi_step_indicators = [
            "كيف ولماذا", "العلاقة بين", "قارن بين", "الفرق و", 
            "اشرح عملية", "مراحل", "خطوات"
        ]
        return any(indicator in question for indicator in multi_step_indicators)
    
    def _decompose(self, question: str) -> List[str]:
        """Simple decomposition (can be enhanced with LLM)"""
        # For now, return original + simplified version
        return [question]
    
    def _synthesize_answer(self, question: str, steps: List[Dict], contexts: List[Dict]) -> str:
        """Combine intermediate answers into final answer"""
        if len(steps) == 1:
            return steps[0]["answer"]
        
        # Combine answers
        synthesis = f"بناءً على تحليل متعدد المراحل:\n\n"
        for i, step in enumerate(steps, 1):
            synthesis += f"{i}. {step['answer']}\n\n"
        
        return synthesis.strip()
