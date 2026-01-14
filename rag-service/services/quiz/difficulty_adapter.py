"""
Difficulty Adapter - Adjusts quiz generation based on difficulty level
Implements Bloom's Taxonomy and cognitive load theory
"""
import logging
from typing import List, Dict, Optional, Tuple
from .quiz_models import QuizDifficulty, QuestionType, QuizGenerationConfig

logger = logging.getLogger(__name__)


class DifficultyAdapter:
    """
    Adapts quiz generation parameters based on difficulty level.
    
    Implements:
    - Bloom's Taxonomy alignment
    - Cognitive load management
    - Distractor quality adjustment
    - Context complexity selection
    """
    
    def __init__(self):
        # Bloom's Taxonomy verbs for each level
        self.bloom_verbs = {
            "remember": ["define", "list", "name", "recall", "identify", "state", "match"],
            "understand": ["explain", "describe", "summarize", "classify", "compare", "interpret"],
            "apply": ["use", "solve", "demonstrate", "calculate", "apply", "illustrate"],
            "analyze": ["analyze", "differentiate", "distinguish", "examine", "compare", "contrast"],
            "evaluate": ["evaluate", "judge", "justify", "argue", "assess", "critique"],
            "create": ["design", "construct", "develop", "formulate", "propose", "create"]
        }
        
        # Arabic Bloom's verbs
        self.bloom_verbs_ar = {
            "remember": ["عرّف", "اذكر", "سمِّ", "حدد", "تعرّف على"],
            "understand": ["اشرح", "صف", "لخّص", "صنّف", "قارن", "فسّر"],
            "apply": ["استخدم", "حل", "طبّق", "احسب", "وضّح"],
            "analyze": ["حلّل", "ميّز", "افحص", "قارن وقابل"],
            "evaluate": ["قيّم", "احكم", "برّر", "ناقش", "انتقد"],
            "create": ["صمّم", "أنشئ", "طوّر", "اقترح", "ابتكر"]
        }
        
        # Difficulty configurations
        self.difficulty_configs = {
            QuizDifficulty.EASY: {
                "bloom_levels": ["remember", "understand"],
                "context_selection": "explicit",  # Direct quotes from content
                "distractor_quality": "obvious",  # Easy to eliminate
                "question_complexity": "single_concept",
                "answer_length": "short",
                "time_multiplier": 1.0,
                "partial_credit": True,
                "hints_available": True,
                "mcq_options": 4,
                "true_false_ratio": 0.6,  # 60% true statements
            },
            QuizDifficulty.MEDIUM: {
                "bloom_levels": ["understand", "apply", "analyze"],
                "context_selection": "paraphrased",
                "distractor_quality": "plausible",
                "question_complexity": "multi_concept",
                "answer_length": "medium",
                "time_multiplier": 1.2,
                "partial_credit": True,
                "hints_available": False,
                "mcq_options": 4,
                "true_false_ratio": 0.5,
            },
            QuizDifficulty.HARD: {
                "bloom_levels": ["analyze", "evaluate", "create"],
                "context_selection": "synthesized",
                "distractor_quality": "sophisticated",
                "question_complexity": "integration",
                "answer_length": "detailed",
                "time_multiplier": 1.5,
                "partial_credit": False,
                "hints_available": False,
                "mcq_options": 5,
                "true_false_ratio": 0.4,
            },
            QuizDifficulty.ADAPTIVE: {
                # Starts medium, adjusts based on performance
                "bloom_levels": ["understand", "apply"],
                "context_selection": "mixed",
                "distractor_quality": "plausible",
                "question_complexity": "progressive",
                "answer_length": "medium",
                "time_multiplier": 1.3,
                "partial_credit": True,
                "hints_available": False,
                "mcq_options": 4,
                "true_false_ratio": 0.5,
            }
        }
    
    def get_config(self, difficulty: QuizDifficulty) -> Dict:
        """Get configuration for difficulty level"""
        return self.difficulty_configs[difficulty]
    
    def get_question_prompt_modifiers(
        self,
        difficulty: QuizDifficulty,
        question_type: QuestionType,
        language: str = "ar"
    ) -> Dict:
        """
        Get prompt modifiers for question generation based on difficulty
        
        Returns:
            Dict with prompt instructions, bloom verbs, and constraints
        """
        config = self.difficulty_configs[difficulty]
        bloom_levels = config["bloom_levels"]
        
        # Get appropriate verbs
        verbs = self.bloom_verbs_ar if language == "ar" else self.bloom_verbs
        available_verbs = []
        for level in bloom_levels:
            available_verbs.extend(verbs.get(level, []))
        
        # Question type specific modifiers
        type_modifiers = self._get_type_modifiers(question_type, difficulty, language)
        
        return {
            "bloom_levels": bloom_levels,
            "bloom_verbs": available_verbs,
            "complexity": config["question_complexity"],
            "context_selection": config["context_selection"],
            "distractor_quality": config["distractor_quality"],
            "answer_length": config["answer_length"],
            **type_modifiers
        }
    
    def _get_type_modifiers(
        self,
        question_type: QuestionType,
        difficulty: QuizDifficulty,
        language: str
    ) -> Dict:
        """Get modifiers specific to question type and difficulty"""
        
        config = self.difficulty_configs[difficulty]
        
        if question_type in [QuestionType.MCQ, QuestionType.MCQ_MULTI]:
            return self._get_mcq_modifiers(difficulty, language, config)
        elif question_type == QuestionType.TRUE_FALSE:
            return self._get_true_false_modifiers(difficulty, language, config)
        elif question_type in [QuestionType.SHORT_ANSWER, QuestionType.LONG_ANSWER]:
            return self._get_qa_modifiers(difficulty, language, config)
        elif question_type == QuestionType.FILL_BLANK:
            return self._get_fill_blank_modifiers(difficulty, language, config)
        elif question_type == QuestionType.MATCHING:
            return self._get_matching_modifiers(difficulty, language, config)
        elif question_type == QuestionType.ORDERING:
            return self._get_ordering_modifiers(difficulty, language, config)
        
        return {}
    
    def _get_mcq_modifiers(self, difficulty: QuizDifficulty, language: str, config: Dict) -> Dict:
        """MCQ-specific modifiers"""
        
        distractor_instructions = {
            "obvious": {
                "ar": """
                اجعل الخيارات الخاطئة واضحة نسبياً:
                - استخدم معلومات خاطئة بشكل واضح
                - تجنب الخيارات المشابهة جداً للإجابة الصحيحة
                - اجعل خياراً واحداً على الأقل خارج السياق تماماً
                """,
                "en": """
                Make incorrect options relatively obvious:
                - Use clearly incorrect information
                - Avoid options very similar to correct answer
                - Make at least one option completely out of context
                """
            },
            "plausible": {
                "ar": """
                اجعل الخيارات الخاطئة منطقية ومقنعة:
                - استخدم مفاهيم من نفس الموضوع
                - اجعل الخيارات متقاربة في الطول والأسلوب
                - استخدم أخطاء شائعة كخيارات خاطئة
                """,
                "en": """
                Make incorrect options plausible and convincing:
                - Use concepts from the same topic
                - Keep options similar in length and style
                - Use common misconceptions as distractors
                """
            },
            "sophisticated": {
                "ar": """
                اجعل الخيارات الخاطئة متقدمة ودقيقة:
                - استخدم فروقات دقيقة بين الخيارات
                - أدرج خيارات صحيحة جزئياً
                - استخدم "كل ما سبق" أو "لا شيء مما سبق" بحكمة
                - اجعل التمييز يتطلب فهماً عميقاً
                """,
                "en": """
                Make incorrect options sophisticated and nuanced:
                - Use subtle differences between options
                - Include partially correct options
                - Use "all of the above" or "none of the above" wisely
                - Require deep understanding to distinguish
                """
            }
        }
        
        return {
            "num_options": config["mcq_options"],
            "distractor_instructions": distractor_instructions[config["distractor_quality"]][language],
            "option_style": "similar_length" if difficulty != QuizDifficulty.EASY else "varied"
        }
    
    def _get_true_false_modifiers(self, difficulty: QuizDifficulty, language: str, config: Dict) -> Dict:
        """True/False specific modifiers"""
        
        instructions = {
            QuizDifficulty.EASY: {
                "ar": """
                أنشئ جمل صحيحة/خاطئة واضحة:
                - استخدم معلومات مباشرة من النص
                - تجنب النفي المزدوج
                - اجعل الجملة تتناول فكرة واحدة فقط
                """,
                "en": """
                Create clear true/false statements:
                - Use direct information from text
                - Avoid double negatives
                - Focus on single concept per statement
                """
            },
            QuizDifficulty.MEDIUM: {
                "ar": """
                أنشئ جمل تتطلب فهماً:
                - استخدم إعادة صياغة للمعلومات
                - أضف تفاصيل قد تكون صحيحة أو خاطئة
                - استخدم كلمات مثل "دائماً" و"أبداً" بحذر
                """,
                "en": """
                Create statements requiring understanding:
                - Paraphrase information
                - Add details that may be true or false
                - Use words like "always" and "never" carefully
                """
            },
            QuizDifficulty.HARD: {
                "ar": """
                أنشئ جمل تتطلب تحليلاً:
                - ادمج عدة مفاهيم في جملة واحدة
                - استخدم استنتاجات منطقية قد تكون خاطئة
                - أضف استثناءات دقيقة تغير صحة الجملة
                """,
                "en": """
                Create statements requiring analysis:
                - Combine multiple concepts in one statement
                - Use logical inferences that may be incorrect
                - Add subtle exceptions that change validity
                """
            }
        }
        
        return {
            "true_ratio": config["true_false_ratio"],
            "statement_instructions": instructions.get(difficulty, instructions[QuizDifficulty.MEDIUM])[language]
        }
    
    def _get_qa_modifiers(self, difficulty: QuizDifficulty, language: str, config: Dict) -> Dict:
        """Question-Answer specific modifiers"""
        
        length_guidelines = {
            "short": {"min_words": 20, "max_words": 50},
            "medium": {"min_words": 50, "max_words": 150},
            "detailed": {"min_words": 100, "max_words": 300}
        }
        
        rubric_complexity = {
            QuizDifficulty.EASY: {
                "ar": ["ذكر المفهوم الأساسي", "استخدام مصطلح صحيح"],
                "en": ["Mention main concept", "Use correct terminology"]
            },
            QuizDifficulty.MEDIUM: {
                "ar": ["شرح المفهوم", "ربط المفاهيم", "إعطاء مثال"],
                "en": ["Explain concept", "Connect concepts", "Provide example"]
            },
            QuizDifficulty.HARD: {
                "ar": ["تحليل عميق", "تقييم نقدي", "ربط مع مواضيع أخرى", "استنتاج منطقي"],
                "en": ["Deep analysis", "Critical evaluation", "Cross-topic connection", "Logical inference"]
            }
        }
        
        return {
            "answer_length": length_guidelines[config["answer_length"]],
            "rubric_criteria": rubric_complexity.get(difficulty, rubric_complexity[QuizDifficulty.MEDIUM])[language],
            "require_examples": difficulty != QuizDifficulty.EASY,
            "require_justification": difficulty == QuizDifficulty.HARD
        }
    
    def _get_fill_blank_modifiers(self, difficulty: QuizDifficulty, language: str, config: Dict) -> Dict:
        """Fill in the blank specific modifiers"""
        
        return {
            "num_blanks": 1 if difficulty == QuizDifficulty.EASY else (2 if difficulty == QuizDifficulty.MEDIUM else 3),
            "blank_type": "key_term" if difficulty == QuizDifficulty.EASY else "concept",
            "context_length": "sentence" if difficulty == QuizDifficulty.EASY else "paragraph",
            "accept_synonyms": difficulty != QuizDifficulty.HARD
        }
    
    def _get_matching_modifiers(self, difficulty: QuizDifficulty, language: str, config: Dict) -> Dict:
        """Matching question specific modifiers"""
        
        return {
            "num_pairs": 4 if difficulty == QuizDifficulty.EASY else (6 if difficulty == QuizDifficulty.MEDIUM else 8),
            "extra_options": 0 if difficulty == QuizDifficulty.EASY else (1 if difficulty == QuizDifficulty.MEDIUM else 2),
            "similarity_level": "distinct" if difficulty == QuizDifficulty.EASY else "related"
        }
    
    def _get_ordering_modifiers(self, difficulty: QuizDifficulty, language: str, config: Dict) -> Dict:
        """Ordering question specific modifiers"""
        
        return {
            "num_items": 4 if difficulty == QuizDifficulty.EASY else (6 if difficulty == QuizDifficulty.MEDIUM else 8),
            "ordering_type": "chronological" if difficulty == QuizDifficulty.EASY else "logical",
            "partial_credit": config["partial_credit"]
        }
    
    def calculate_points(
        self,
        question_type: QuestionType,
        difficulty: QuizDifficulty
    ) -> float:
        """Calculate points for a question based on type and difficulty"""
        
        base_points = {
            QuestionType.MCQ: 1.0,
            QuestionType.MCQ_MULTI: 1.5,
            QuestionType.TRUE_FALSE: 0.5,
            QuestionType.FILL_BLANK: 1.0,
            QuestionType.SHORT_ANSWER: 2.0,
            QuestionType.LONG_ANSWER: 5.0,
            QuestionType.MATCHING: 2.0,
            QuestionType.ORDERING: 2.0
        }
        
        return base_points.get(question_type, 1.0) * difficulty.multiplier
    
    def estimate_time_seconds(
        self,
        question_type: QuestionType,
        difficulty: QuizDifficulty
    ) -> int:
        """Estimate time needed for a question"""
        
        base_time = {
            QuestionType.MCQ: 45,
            QuestionType.MCQ_MULTI: 60,
            QuestionType.TRUE_FALSE: 30,
            QuestionType.FILL_BLANK: 45,
            QuestionType.SHORT_ANSWER: 120,
            QuestionType.LONG_ANSWER: 300,
            QuestionType.MATCHING: 90,
            QuestionType.ORDERING: 60
        }
        
        config = self.difficulty_configs[difficulty]
        return int(base_time.get(question_type, 60) * config["time_multiplier"])
    
    def adjust_for_performance(
        self,
        current_difficulty: QuizDifficulty,
        correct_rate: float,
        question_index: int,
        total_questions: int
    ) -> QuizDifficulty:
        """
        Adjust difficulty for adaptive quizzes based on performance
        
        Args:
            current_difficulty: Current difficulty level
            correct_rate: Percentage of correct answers so far
            question_index: Current question number
            total_questions: Total questions in quiz
        
        Returns:
            Adjusted difficulty level
        """
        if current_difficulty != QuizDifficulty.ADAPTIVE:
            return current_difficulty
        
        # Don't adjust in first 3 questions
        if question_index < 3:
            return QuizDifficulty.MEDIUM
        
        # Adjust based on performance
        if correct_rate >= 0.85:
            return QuizDifficulty.HARD
        elif correct_rate >= 0.60:
            return QuizDifficulty.MEDIUM
        else:
            return QuizDifficulty.EASY


# Global instance
difficulty_adapter = DifficultyAdapter()
