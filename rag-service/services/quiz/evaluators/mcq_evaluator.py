"""
MCQ Evaluator - Grades multiple choice questions
"""
import logging
from typing import Any
from ..quiz_models import QuestionType, MCQQuestion, QuestionResult

logger = logging.getLogger(__name__)


class MCQEvaluator:
    """Evaluates multiple choice question answers"""
    
    def evaluate(self, question: MCQQuestion, student_answer: Any) -> QuestionResult:
        """Evaluate MCQ answer"""
        
        # Normalize answer
        student_answer_str = str(student_answer).lower().strip()
        correct_answer_str = str(question.correct_answer).lower().strip()
        
        is_correct = student_answer_str == correct_answer_str
        
        return QuestionResult(
            question_id=question.id,
            question_type=question.question_type,
            student_answer=student_answer,
            correct_answer=question.correct_answer,
            is_correct=is_correct,
            partial_credit=1.0 if is_correct else 0.0,
            points_earned=question.points if is_correct else 0,
            points_possible=question.points,
            feedback=question.explanation if not is_correct else "إجابة صحيحة!",
            explanation=question.explanation
        )
