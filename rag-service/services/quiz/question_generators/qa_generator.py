"""
QA Question Generator - Generates short answer and long answer questions
"""
import json
import re
import logging
from typing import List, Dict

from .base_generator import BaseQuestionGenerator
from ..quiz_models import (
    QuizGenerationConfig, QuestionType, EvaluationMethod,
    QuizQuestion, ShortAnswerQuestion, LongAnswerQuestion
)

logger = logging.getLogger(__name__)


class QAGenerator(BaseQuestionGenerator):
    """Generates open-ended questions (short answer and long answer)"""
    
    def __init__(self, llm_service, embedding_service):
        super().__init__(llm_service, embedding_service)
        self.current_question_type = QuestionType.SHORT_ANSWER  # Default
    
    @property
    def question_type(self) -> QuestionType:
        return self.current_question_type
    
    async def generate(
        self,
        config: QuizGenerationConfig,
        contexts: List[Dict],
        num_questions: int,
        existing_questions: List[QuizQuestion] = None,
        question_type: QuestionType = None
    ) -> List[QuizQuestion]:
        """Generate QA questions"""
        
        if question_type:
            self.current_question_type = question_type
        
        is_long = self.current_question_type == QuestionType.LONG_ANSWER
        
        logger.info(f"🎯 Generating {num_questions} {'Long Answer' if is_long else 'Short Answer'} questions at {config.difficulty.value} difficulty")
        
        modifiers = self.get_difficulty_modifiers(config)
        selected_contexts = self.select_contexts_for_difficulty(contexts, config, num_questions * 3)
        prompt = self.build_prompt(config, selected_contexts, num_questions, modifiers)
        
        try:
            response = await self._call_llm(prompt, config)
            questions = self.parse_response(response, config)
            
            valid_questions = [q for q in questions if self.validate_question(q, contexts)]
            unique_questions = self.deduplicate_questions(valid_questions, existing_questions or [])
            
            for q in unique_questions:
                q.points = self.calculate_points(config)
                q.estimated_time_seconds = self.estimate_time(config)
                q.bloom_level = self.assign_bloom_level(q.question_text, config)
                q.difficulty = config.difficulty
            
            logger.info(f"✅ Generated {len(unique_questions)} valid {'Long Answer' if is_long else 'Short Answer'} questions")
            return unique_questions[:num_questions]
        
        except Exception as e:
            logger.error(f"❌ QA generation failed: {e}", exc_info=True)
            return []
    
    def build_prompt(
        self,
        config: QuizGenerationConfig,
        contexts: List[Dict],
        num_questions: int,
        difficulty_modifiers: Dict
    ) -> str:
        """Build QA generation prompt"""
        
        context_text = self.format_contexts(contexts)
        is_long = self.current_question_type == QuestionType.LONG_ANSWER
        answer_length = difficulty_modifiers.get('answer_length', {})
        rubric_criteria = difficulty_modifiers.get('rubric_criteria', [])
        
        if config.language == "ar":
            if is_long:
                prompt = f"""أنت خبير في إنشاء أسئلة مقالية تعليمية.

📚 المحتوى المصدري:
{context_text}

📋 المهمة:
أنشئ {num_questions} سؤال مقالي بمستوى صعوبة: {config.difficulty.value}

📝 متطلبات الأسئلة:
1. كل سؤال يجب أن يكون قابلاً للإجابة من المحتوى المقدم
2. طول الإجابة المتوقع: {answer_length.get('min_words', 100)}-{answer_length.get('max_words', 500)} كلمة
3. يجب أن تتطلب الإجابة تحليلاً عميقاً وربطاً بين المفاهيم
4. أضف معايير التقييم (rubric) لكل سؤال

📊 معايير التقييم المقترحة:
{chr(10).join(f'- {criterion}' for criterion in rubric_criteria)}

📊 صيغة الإخراج (JSON):
```json
{{
  "questions": [
    {{
      "question_text": "نص السؤال",
      "reference_answer": "إجابة مرجعية نموذجية",
      "key_concepts": ["المفهوم 1", "المفهوم 2"],
      "rubric": {{
        "accuracy": 2.0,
        "completeness": 2.0,
        "analysis": 2.0,
        "organization": 1.5,
        "examples": 1.5
      }}
    }}
  ]
}}
```
⚠️ مهم: أرجع JSON فقط."""
            else:
                prompt = f"""أنت خبير في إنشاء أسئلة إجابة قصيرة تعليمية.

📚 المحتوى المصدري:
{context_text}

📋 المهمة:
أنشئ {num_questions} سؤال إجابة قصيرة بمستوى صعوبة: {config.difficulty.value}

📝 متطلبات الأسئلة:
1. كل سؤال يجب أن يكون قابلاً للإجابة من المحتوى المقدم
2. طول الإجابة المتوقع: {answer_length.get('min_words', 20)}-{answer_length.get('max_words', 50)} كلمة (1-2 جملة)
3. يجب أن تتطلب الإجابة فهماً وشرحاً مختصراً

📊 صيغة الإخراج (JSON):
```json
{{
  "questions": [
    {{
      "question_text": "نص السؤال",
      "reference_answer": "إجابة مرجعية نموذجية",
      "key_concepts": ["المفهوم الأساسي 1", "المفهوم الأساسي 2"]
    }}
  ]
}}
```
⚠️ مهم: أرجع JSON فقط."""
        else:
            if is_long:
                prompt = f"""You are an expert in creating educational essay questions.

📚 Source Content:
{context_text}

📋 Task:
Create {num_questions} essay questions at {config.difficulty.value} difficulty level.

📝 Question Requirements:
1. Each question must be answerable from the provided content
2. Expected answer length: {answer_length.get('min_words', 100)}-{answer_length.get('max_words', 500)} words
3. Answer should require deep analysis and concept connections
4. Add evaluation rubric for each question

📊 Suggested Rubric Criteria:
{chr(10).join(f'- {criterion}' for criterion in rubric_criteria)}

📊 Output Format (JSON):
```json
{{
  "questions": [
    {{
      "question_text": "Question text",
      "reference_answer": "Model reference answer",
      "key_concepts": ["Concept 1", "Concept 2"],
      "rubric": {{
        "accuracy": 2.0,
        "completeness": 2.0,
        "analysis": 2.0,
        "organization": 1.5,
        "examples": 1.5
      }}
    }}
  ]
}}
```
⚠️ Important: Return JSON only."""
            else:
                prompt = f"""You are an expert in creating educational short answer questions.

📚 Source Content:
{context_text}

📋 Task:
Create {num_questions} short answer questions at {config.difficulty.value} difficulty level.

📝 Question Requirements:
1. Each question must be answerable from the provided content
2. Expected answer length: {answer_length.get('min_words', 20)}-{answer_length.get('max_words', 50)} words (1-2 sentences)
3. Answer should require understanding and brief explanation

📊 Output Format (JSON):
```json
{{
  "questions": [
    {{
      "question_text": "Question text",
      "reference_answer": "Model reference answer",
      "key_concepts": ["Key concept 1", "Key concept 2"]
    }}
  ]
}}
```
⚠️ Important: Return JSON only."""
        
        return prompt
    
    def parse_response(self, response: str, config: QuizGenerationConfig) -> List[QuizQuestion]:
        """Parse LLM response into QA question objects"""
        
        questions = []
        
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if not json_match:
                logger.error("No JSON found in response")
                return []
            
            data = json.loads(json_match.group())
            raw_questions = data.get('questions', [])
            
            for i, q in enumerate(raw_questions, 1):
                try:
                    if self.current_question_type == QuestionType.LONG_ANSWER:
                        question = LongAnswerQuestion(
                            id=i,
                            question_text=q.get('question_text', ''),
                            reference_answer=q.get('reference_answer', ''),
                            key_concepts=q.get('key_concepts', []),
                            rubric=q.get('rubric', {"accuracy": 2.0, "completeness": 2.0, "analysis": 2.0}),
                            min_words=100,
                            max_words=500,
                            evaluation_method=EvaluationMethod.RUBRIC_BASED,
                            difficulty=config.difficulty,
                            source_chunk_ids=[]
                        )
                    else:
                        question = ShortAnswerQuestion(
                            id=i,
                            question_text=q.get('question_text', ''),
                            reference_answer=q.get('reference_answer', ''),
                            key_concepts=q.get('key_concepts', []),
                            max_words=50,
                            evaluation_method=EvaluationMethod.LLM_GRADING,
                            difficulty=config.difficulty,
                            source_chunk_ids=[]
                        )
                    
                    questions.append(question)
                
                except Exception as e:
                    logger.warning(f"Failed to parse question {i}: {e}")
                    continue
            
            return questions
        
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}")
            return []
    
    def validate_question(self, question: QuizQuestion, contexts: List[Dict]) -> bool:
        """Validate QA question"""
        
        if not super().validate_question(question, contexts):
            return False
        
        if isinstance(question, (ShortAnswerQuestion, LongAnswerQuestion)):
            if not question.reference_answer or len(question.reference_answer) < 10:
                logger.warning("Reference answer too short")
                return False
        
        return True
