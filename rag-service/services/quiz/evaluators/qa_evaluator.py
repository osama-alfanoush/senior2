"""
QA Evaluator - LLM-based grading for open-ended questions
Implements semantic evaluation, rubric-based scoring, and feedback generation
"""
import json
import re
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from ..quiz_models import (
    QuestionType, ShortAnswerQuestion, LongAnswerQuestion,
    QuestionResult, EvaluationMethod
)

logger = logging.getLogger(__name__)


@dataclass
class EvaluationCriteria:
    """Criteria for evaluating an answer"""
    name: str
    description: str
    max_points: float
    weight: float = 1.0


@dataclass
class CriterionScore:
    """Score for a single criterion"""
    criterion: str
    score: float
    max_score: float
    feedback: str


class QAEvaluator:
    """
    Evaluates open-ended question answers using multiple methods:
    1. Semantic similarity with reference answer
    2. Key concept coverage
    3. LLM-based rubric evaluation
    4. Factual accuracy against source contexts
    """
    
    def __init__(self, llm_service, embedding_service):
        self.llm_service = llm_service
        self.embedding_service = embedding_service
        
        # Default rubric for short answers
        self.short_answer_rubric = [
            EvaluationCriteria("accuracy", "المعلومات صحيحة وموثوقة", 2.0, 0.4),
            EvaluationCriteria("completeness", "الإجابة شاملة وتغطي النقاط الرئيسية", 2.0, 0.3),
            EvaluationCriteria("clarity", "الإجابة واضحة ومفهومة", 1.0, 0.2),
            EvaluationCriteria("terminology", "استخدام المصطلحات الصحيحة", 1.0, 0.1)
        ]
        
        # Default rubric for long answers
        self.long_answer_rubric = [
            EvaluationCriteria("accuracy", "المعلومات صحيحة وموثوقة", 2.0, 0.25),
            EvaluationCriteria("completeness", "الإجابة شاملة وتغطي جميع النقاط", 2.0, 0.25),
            EvaluationCriteria("analysis", "التحليل العميق والربط بين المفاهيم", 2.0, 0.2),
            EvaluationCriteria("organization", "تنظيم الإجابة وترتيبها المنطقي", 1.5, 0.15),
            EvaluationCriteria("examples", "استخدام أمثلة داعمة", 1.5, 0.1),
            EvaluationCriteria("language", "جودة اللغة والمصطلحات", 1.0, 0.05)
        ]
    
    async def evaluate(
        self,
        question: ShortAnswerQuestion | LongAnswerQuestion,
        student_answer: str,
        source_contexts: List[Dict] = None,
        method: EvaluationMethod = None
    ) -> QuestionResult:
        """
        Evaluate a student's answer
        
        Args:
            question: The question being answered
            student_answer: Student's answer text
            source_contexts: Original source contexts for fact-checking
            method: Evaluation method to use (defaults to question's method)
        
        Returns:
            QuestionResult with scores and feedback
        """
        if source_contexts is None:
            source_contexts = []
            
        method = method or question.evaluation_method
        
        logger.info(f"📝 Evaluating answer using {method.value} method")
        
        # Get scores from different evaluation methods
        scores = {}
        
        # 1. Semantic similarity score
        semantic_score = await self._evaluate_semantic_similarity(
            student_answer,
            question.reference_answer
        )
        scores['semantic'] = semantic_score
        
        # 2. Key concept coverage
        concept_score, missing_concepts = await self._evaluate_concept_coverage(
            student_answer,
            question.key_concepts
        )
        scores['concepts'] = concept_score
        
        # 3. Factual accuracy against contexts
        accuracy_score = 1.0  # Default
        if source_contexts:
            accuracy_score = await self._evaluate_factual_accuracy(
                student_answer,
                source_contexts
            )
        scores['accuracy'] = accuracy_score
        
        # 4. LLM-based rubric evaluation (if enabled)
        if method in [EvaluationMethod.LLM_GRADING, EvaluationMethod.RUBRIC_BASED]:
            rubric = self._get_rubric(question)
            rubric_scores = await self._evaluate_with_rubric(
                question,
                student_answer,
                source_contexts,
                rubric
            )
            scores['rubric'] = rubric_scores
        
        # Calculate final score
        final_score, max_score = self._calculate_final_score(scores, question)
        
        # Generate feedback
        feedback = await self._generate_feedback(
            question,
            student_answer,
            scores,
            missing_concepts
        )
        
        # Determine if correct (partial credit allowed)
        is_correct = final_score >= (max_score * 0.7)  # 70% threshold
        partial_credit = final_score / max_score if max_score > 0 else 0
        
        return QuestionResult(
            question_id=question.id,
            question_type=question.question_type,
            student_answer=student_answer,
            correct_answer=question.reference_answer,
            is_correct=is_correct,
            partial_credit=partial_credit,
            points_earned=final_score,
            points_possible=max_score,
            feedback=feedback,
            explanation=question.explanation
        )
    
    async def _evaluate_semantic_similarity(
        self,
        student_answer: str,
        reference_answer: str
    ) -> float:
        """Calculate semantic similarity between student and reference answers"""
        
        try:
            # Get embeddings
            student_emb = np.array(self.embedding_service.embed_query(student_answer))
            reference_emb = np.array(self.embedding_service.embed_query(reference_answer))
            
            # Cosine similarity
            similarity = np.dot(student_emb, reference_emb) / (
                np.linalg.norm(student_emb) * np.linalg.norm(reference_emb)
            )
            
            return float(max(0, similarity))
        
        except Exception as e:
            logger.warning(f"Semantic similarity failed: {e}")
            return 0.5  # Default middle score
    
    async def _evaluate_concept_coverage(
        self,
        student_answer: str,
        key_concepts: List[str]
    ) -> Tuple[float, List[str]]:
        """Check which key concepts are covered in the answer"""
        
        if not key_concepts:
            return 1.0, []
        
        answer_lower = student_answer.lower()
        missing_concepts = []
        covered_count = 0
        
        for concept in key_concepts:
            # Simple word matching (can be enhanced with embeddings)
            concept_words = concept.lower().split()
            if any(word in answer_lower for word in concept_words):
                covered_count += 1
            else:
                missing_concepts.append(concept)
        
        coverage_score = covered_count / len(key_concepts)
        return coverage_score, missing_concepts
    
    async def _evaluate_factual_accuracy(
        self,
        student_answer: str,
        source_contexts: List[Dict]
    ) -> float:
        """Check if answer facts align with source contexts"""
        
        if not source_contexts:
            return 1.0
        
        # Combine context texts
        context_text = " ".join([
            ctx.get('chunk_text', '') or ctx.get('text', '')
            for ctx in source_contexts[:5]
        ])
        
        # Use embedding similarity as proxy for factual alignment
        try:
            answer_emb = np.array(self.embedding_service.embed_query(student_answer))
            context_emb = np.array(self.embedding_service.embed_query(context_text[:2000]))
            
            similarity = np.dot(answer_emb, context_emb) / (
                np.linalg.norm(answer_emb) * np.linalg.norm(context_emb)
            )
            
            return float(max(0, similarity))
        
        except Exception as e:
            logger.warning(f"Factual accuracy check failed: {e}")
            return 0.5
    
    async def _evaluate_with_rubric(
        self,
        question: ShortAnswerQuestion | LongAnswerQuestion,
        student_answer: str,
        source_contexts: List[Dict],
        rubric: List[EvaluationCriteria]
    ) -> List[CriterionScore]:
        """Use LLM to evaluate answer against rubric criteria"""
        
        # Build evaluation prompt
        rubric_text = "\n".join([
            f"- {c.name}: {c.description} (حد أقصى {c.max_points} نقاط)"
            for c in rubric
        ])
        
        context_text = "\n".join([
            (ctx.get('chunk_text', '') or ctx.get('text', ''))[:500]
            for ctx in source_contexts[:3]
        ]) if source_contexts else ""
        
        prompt = f"""أنت مقيّم تعليمي خبير. قيّم الإجابة التالية بناءً على المعايير المحددة.

📝 السؤال: {question.question_text}

📚 الإجابة المرجعية: {question.reference_answer}

✏️ إجابة الطالب: {student_answer}

{f'📖 المصادر الأصلية:\n{context_text}' if context_text else ''}

📊 معايير التقييم:
{rubric_text}

📋 المطلوب:
قيّم إجابة الطالب لكل معيار وأعطِ درجة من 0 إلى الحد الأقصى.

📊 صيغة الإخراج (JSON):
```json
{{
  "criteria_scores": [
    {{
      "criterion": "اسم المعيار",
      "score": 1.5,
      "max_score": 2.0,
      "feedback": "تعليق على الأداء في هذا المعيار"
    }}
  ],
  "overall_feedback": "تعليق عام على الإجابة"
}}

⚠️ كن موضوعياً وعادلاً في التقييم. أرجع JSON فقط."""
        
        try:
            # Call LLM using the service
            if hasattr(self.llm_service, '_call_ollama_async'):
                result = await self.llm_service._call_ollama_async(prompt, None)
                result_text = result.get('answer', '')
            elif hasattr(self.llm_service, '_call_huggingface_async'):
                result = await self.llm_service._call_huggingface_async(prompt, None)
                result_text = result.get('answer', '')
            else:
                logger.warning("LLM service not available for rubric evaluation")
                result_text = ""
            
            # Parse response
            json_match = re.search(r'\{[\s\S]*\}', result_text)
            if json_match:
                data = json.loads(json_match.group())
                
                return [
                    CriterionScore(
                        criterion=cs.get('criterion', ''),
                        score=float(cs.get('score', 0)),
                        max_score=float(cs.get('max_score', 1)),
                        feedback=cs.get('feedback', '')
                    )
                    for cs in data.get('criteria_scores', [])
                ]
        
        except Exception as e:
            logger.error(f"Rubric evaluation failed: {e}")
        
        # Fallback: return default scores
        return [
            CriterionScore(c.name, c.max_points * 0.5, c.max_points, "تقييم تلقائي")
            for c in rubric
        ]
    
    def _get_rubric(self, question) -> List[EvaluationCriteria]:
        """Get appropriate rubric for question type"""
        
        if isinstance(question, LongAnswerQuestion) and hasattr(question, 'rubric') and question.rubric:
            return [
                EvaluationCriteria(name, name, points)
                for name, points in question.rubric.items()
            ]
        
        if question.question_type == QuestionType.LONG_ANSWER:
            return self.long_answer_rubric
        else:
            return self.short_answer_rubric
    
    def _calculate_final_score(
        self,
        scores: Dict,
        question: ShortAnswerQuestion | LongAnswerQuestion
    ) -> Tuple[float, float]:
        """Calculate final score from component scores"""
        
        max_score = question.points
        
        if 'rubric' in scores and scores['rubric']:
            # Use rubric scores
            rubric_total = sum(cs.score for cs in scores['rubric'])
            rubric_max = sum(cs.max_score for cs in scores['rubric'])
            
            if rubric_max > 0:
                final_score = (rubric_total / rubric_max) * max_score
                return round(final_score, 2), max_score
        
        # Fallback: weighted average of component scores
        weights = {
            'semantic': 0.4,
            'concepts': 0.3,
            'accuracy': 0.3
        }
        
        weighted_sum = sum(
            scores.get(k, 0) * w
            for k, w in weights.items()
        )
        
        final_score = weighted_sum * max_score
        return round(final_score, 2), max_score
    
    async def _generate_feedback(
        self,
        question: ShortAnswerQuestion | LongAnswerQuestion,
        student_answer: str,
        scores: Dict,
        missing_concepts: List[str]
    ) -> str:
        """Generate constructive feedback for the student"""
        
        feedback_parts = []
        
        # Concept coverage feedback
        if missing_concepts:
            feedback_parts.append(
                f"المفاهيم الناقصة: {', '.join(missing_concepts)}"
            )
        
        # Score-based feedback
        semantic_score = scores.get('semantic', 0)
        if semantic_score < 0.5:
            feedback_parts.append(
                "الإجابة تحتاج إلى مزيد من التفصيل والدقة."
            )
        elif semantic_score < 0.7:
            feedback_parts.append(
                "الإجابة جيدة ولكن يمكن تحسينها بإضافة المزيد من التفاصيل."
            )
        else:
            feedback_parts.append(
                "إجابة ممتازة ومتوافقة مع المحتوى المطلوب."
            )
        
        # Rubric-based feedback
        if 'rubric' in scores:
            weak_areas = [
                cs.criterion
                for cs in scores['rubric']
                if cs.score < cs.max_score * 0.5
            ]
            if weak_areas:
                feedback_parts.append(
                    f"مجالات للتحسين: {', '.join(weak_areas)}"
                )
        
        return " ".join(feedback_parts) if feedback_parts else "إجابة مقبولة."
