"""
Feedback Generator - Generates overall quiz feedback
"""
import logging
from typing import List, Tuple
from ..quiz_models import QuestionResult, QuizGenerationConfig

logger = logging.getLogger(__name__)


class FeedbackGenerator:
    """Generates comprehensive feedback for quiz results"""
    
    def __init__(self, llm_service=None):
        self.llm_service = llm_service
    
    async def generate_overall_feedback(
        self,
        results: List[QuestionResult],
        config: QuizGenerationConfig
    ) -> Tuple[List[str], List[str], List[str]]:
        """Generate overall feedback: strengths, improvements, recommendations"""
        
        strengths = []
        improvements = []
        recommendations = []
        
        # Analyze by question type
        type_performance = {}
        for r in results:
            q_type = r.question_type.value
            if q_type not in type_performance:
                type_performance[q_type] = []
            type_performance[q_type].append(r.is_correct)
        
        for q_type, correct_list in type_performance.items():
            success_rate = sum(correct_list) / len(correct_list) if correct_list else 0
            
            if success_rate >= 0.8:
                strengths.append(f"أداء ممتاز في أسئلة {q_type}")
            elif success_rate < 0.5:
                improvements.append(f"يحتاج تحسين في أسئلة {q_type}")
        
        # General recommendations based on overall performance
        overall_success = sum(r.is_correct for r in results) / len(results) if results else 0
        
        if overall_success < 0.6:
            recommendations.append("راجع المحتوى الأساسي للمادة")
            recommendations.append("ركز على الفهم قبل الحفظ")
        elif overall_success < 0.8:
            recommendations.append("راجع المفاهيم التي أخطأت فيها")
            recommendations.append("حاول حل أسئلة إضافية للتدريب")
        else:
            recommendations.append("أداء ممتاز! حاول مستوى صعوبة أعلى")
        
        return strengths, improvements, recommendations
