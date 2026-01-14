"""
Quiz Models - Pydantic schemas for quiz generation and evaluation
"""
from pydantic import BaseModel, Field, model_validator
from typing import List, Dict, Optional, Union, Any
from enum import Enum
from datetime import datetime


# ==================== Enums ====================

class QuizDifficulty(str, Enum):
    """Quiz difficulty levels with scoring multipliers"""
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    ADAPTIVE = "adaptive"  # Adjusts based on performance
    
    @property
    def multiplier(self) -> float:
        """Score multiplier for difficulty"""
        return {
            "easy": 1.0,
            "medium": 1.5,
            "hard": 2.0,
            "adaptive": 1.5
        }[self.value]
    
    @property
    def bloom_levels(self) -> List[str]:
        """Bloom's Taxonomy levels for each difficulty"""
        return {
            "easy": ["remember", "understand"],
            "medium": ["understand", "apply", "analyze"],
            "hard": ["analyze", "evaluate", "create"],
            "adaptive": ["understand", "apply", "analyze"]
        }[self.value]


class QuestionType(str, Enum):
    """Supported question types"""
    MCQ = "mcq"                      # Multiple choice (4 options)
    MCQ_MULTI = "mcq_multi"          # Multiple choice (multiple correct)
    TRUE_FALSE = "true_false"        # True/False statements
    FILL_BLANK = "fill_blank"        # Fill in the blank
    SHORT_ANSWER = "short_answer"    # 1-2 sentence answer
    LONG_ANSWER = "long_answer"      # Paragraph answer
    MATCHING = "matching"            # Match pairs
    ORDERING = "ordering"            # Put items in order


class QuizType(str, Enum):
    """Quiz composition types"""
    MCQ_ONLY = "mcq_only"
    TRUE_FALSE_ONLY = "true_false_only"
    QA_ONLY = "qa_only"
    MIXED = "mixed"
    COMPREHENSIVE = "comprehensive"  # All question types


class EvaluationMethod(str, Enum):
    """How answers are evaluated"""
    EXACT_MATCH = "exact_match"
    SEMANTIC_SIMILARITY = "semantic_similarity"
    LLM_GRADING = "llm_grading"
    KEYWORD_MATCHING = "keyword_matching"
    RUBRIC_BASED = "rubric_based"


# ==================== Request Models ====================

class QuizGenerationConfig(BaseModel):
    """Configuration for quiz generation"""
    # Basic settings
    topic: str = Field(..., min_length=3, max_length=500, description="Quiz topic or question")
    course_id: int = Field(..., gt=0)
    difficulty: QuizDifficulty = QuizDifficulty.MEDIUM
    quiz_type: QuizType = QuizType.MIXED
    
    # Question distribution
    num_questions: int = Field(default=10, ge=5, le=50)
    question_distribution: Optional[Dict[str, int]] = None
    
    # Content filtering
    file_id: Optional[int] = None  # Specific file/lecture
    chapter: Optional[str] = None
    exclude_topics: Optional[List[str]] = None
    
    # Advanced settings
    language: str = Field(default="ar", pattern="^(ar|en)$")
    include_explanations: bool = True
    include_hints: bool = False
    time_limit_minutes: Optional[int] = Field(default=None, ge=5, le=180)
    shuffle_questions: bool = True
    shuffle_options: bool = True
    
    # Adaptive settings
    target_pass_rate: float = Field(default=0.7, ge=0.5, le=0.95)
    
    @model_validator(mode='after')
    def validate_distribution(self):
        if self.question_distribution is None:
            return self
        total = sum(self.question_distribution.values())
        if total != self.num_questions:
            raise ValueError(f"Question distribution sum ({total}) must equal num_questions ({self.num_questions})")
        return self
    
    def get_default_distribution(self) -> Dict[str, int]:
        """Get default question distribution based on quiz type"""
        n = self.num_questions
        
        distributions = {
            QuizType.MCQ_ONLY: {QuestionType.MCQ.value: n},
            QuizType.TRUE_FALSE_ONLY: {QuestionType.TRUE_FALSE.value: n},
            QuizType.QA_ONLY: {
                QuestionType.SHORT_ANSWER.value: n // 2, 
                QuestionType.LONG_ANSWER.value: n - n // 2
            },
            QuizType.MIXED: {
                QuestionType.MCQ.value: int(n * 0.5),
                QuestionType.TRUE_FALSE.value: int(n * 0.2),
                QuestionType.SHORT_ANSWER.value: int(n * 0.2),
                QuestionType.FILL_BLANK.value: n - int(n * 0.5) - int(n * 0.2) - int(n * 0.2)
            },
            QuizType.COMPREHENSIVE: {
                QuestionType.MCQ.value: int(n * 0.3),
                QuestionType.MCQ_MULTI.value: int(n * 0.1),
                QuestionType.TRUE_FALSE.value: int(n * 0.15),
                QuestionType.FILL_BLANK.value: int(n * 0.1),
                QuestionType.SHORT_ANSWER.value: int(n * 0.2),
                QuestionType.MATCHING.value: int(n * 0.1),
                QuestionType.LONG_ANSWER.value: n - int(n * 0.3) - int(n * 0.1) - int(n * 0.15) - int(n * 0.1) - int(n * 0.2) - int(n * 0.1)
            }
        }
        
        return distributions.get(self.quiz_type, distributions[QuizType.MIXED])


class QuizSubmission(BaseModel):
    """Student's quiz submission"""
    quiz_id: int
    user_id: int
    answers: Dict[int, Any]  # question_id -> answer
    time_spent_seconds: Optional[int] = None
    submitted_at: datetime = Field(default_factory=datetime.now)


class SingleAnswerEvaluation(BaseModel):
    """Request to evaluate a single answer"""
    question_id: int
    student_answer: str
    include_feedback: bool = True


# ==================== Question Models ====================

class MCQOption(BaseModel):
    """Single MCQ option"""
    id: str  # a, b, c, d
    text: str
    is_correct: bool = False


class BaseQuestion(BaseModel):
    """Base question model"""
    id: int
    question_type: QuestionType
    question_text: str
    difficulty: QuizDifficulty
    points: float = 1.0
    hint: Optional[str] = None
    explanation: Optional[str] = None
    source_chunk_ids: List[int] = []
    bloom_level: Optional[str] = None
    estimated_time_seconds: int = 60
    tags: List[str] = []


class MCQQuestion(BaseQuestion):
    """Multiple choice question"""
    question_type: QuestionType = QuestionType.MCQ
    options: List[MCQOption]
    correct_answer: str  # Option ID (a, b, c, d)
    allow_multiple: bool = False
    correct_answers: Optional[List[str]] = None  # For MCQ_MULTI


class TrueFalseQuestion(BaseQuestion):
    """True/False question"""
    question_type: QuestionType = QuestionType.TRUE_FALSE
    statement: str
    correct_answer: bool
    points: float = 0.5


class FillBlankQuestion(BaseQuestion):
    """Fill in the blank question"""
    question_type: QuestionType = QuestionType.FILL_BLANK
    text_with_blanks: str  # Use ___ for blanks
    correct_answers: List[str]  # Acceptable answers for each blank
    case_sensitive: bool = False


class ShortAnswerQuestion(BaseQuestion):
    """Short answer question (1-2 sentences)"""
    question_type: QuestionType = QuestionType.SHORT_ANSWER
    reference_answer: str
    key_concepts: List[str]  # Must be mentioned
    max_words: int = 50
    evaluation_method: EvaluationMethod = EvaluationMethod.LLM_GRADING


class LongAnswerQuestion(BaseQuestion):
    """Long answer / essay question"""
    question_type: QuestionType = QuestionType.LONG_ANSWER
    reference_answer: str
    rubric: Dict[str, float]  # criterion -> max points
    key_concepts: List[str]
    min_words: int = 100
    max_words: int = 500
    evaluation_method: EvaluationMethod = EvaluationMethod.RUBRIC_BASED


class MatchingQuestion(BaseQuestion):
    """Matching pairs question"""
    question_type: QuestionType = QuestionType.MATCHING
    left_items: List[str]
    right_items: List[str]
    correct_pairs: Dict[int, int]  # left_index -> right_index
    points: float = 2.0


class OrderingQuestion(BaseQuestion):
    """Put items in correct order"""
    question_type: QuestionType = QuestionType.ORDERING
    items: List[str]
    correct_order: List[int]  # Indices in correct order
    points: float = 2.0


# Union type for all questions
QuizQuestion = Union[
    MCQQuestion, TrueFalseQuestion, FillBlankQuestion,
    ShortAnswerQuestion, LongAnswerQuestion, MatchingQuestion, OrderingQuestion
]


# ==================== Response Models ====================

class QuestionResult(BaseModel):
    """Result for a single question"""
    question_id: int
    question_type: QuestionType
    student_answer: Any
    correct_answer: Any
    is_correct: bool
    partial_credit: float = 0.0  # 0.0 to 1.0
    points_earned: float
    points_possible: float
    feedback: Optional[str] = None
    explanation: Optional[str] = None


class QuizResult(BaseModel):
    """Complete quiz result"""
    quiz_id: int
    attempt_id: int
    user_id: int
    
    # Scores
    total_score: float
    max_score: float
    percentage: float
    grade: str  # A, B, C, D, F
    passed: bool
    
    # Breakdown
    question_results: List[QuestionResult]
    by_question_type: Dict[str, Dict[str, float]]  # type -> {correct, total, percentage}
    by_difficulty: Dict[str, Dict[str, float]]
    by_bloom_level: Dict[str, Dict[str, float]]
    
    # Time
    time_spent_seconds: int
    avg_time_per_question: float
    
    # Feedback
    strengths: List[str]
    areas_for_improvement: List[str]
    recommended_topics: List[str]
    
    # Metadata
    submitted_at: datetime
    evaluated_at: datetime


class GeneratedQuiz(BaseModel):
    """Complete generated quiz"""
    id: int
    title: str
    description: str
    config: QuizGenerationConfig
    questions: List[QuizQuestion]
    
    # Metadata
    total_points: float
    estimated_time_minutes: int
    created_at: datetime
    
    # For student view (hide answers)
    def student_view(self) -> Dict:
        """Return quiz without answers"""
        questions_without_answers = []
        for q in self.questions:
            q_dict = q.model_dump()
            # Remove answer fields
            for field in ['correct_answer', 'correct_answers', 'reference_answer', 
                         'correct_pairs', 'correct_order', 'rubric', 'key_concepts']:
                q_dict.pop(field, None)
            # Remove is_correct from MCQ options
            if 'options' in q_dict:
                for opt in q_dict['options']:
                    opt.pop('is_correct', None)
            questions_without_answers.append(q_dict)
        
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "questions": questions_without_answers,
            "total_points": self.total_points,
            "estimated_time_minutes": self.estimated_time_minutes,
            "num_questions": len(self.questions)
        }
