"""
True/False Question Generator
"""
import json
import re
import logging
from typing import List, Dict

from .base_generator import BaseQuestionGenerator
from ..quiz_models import (
    QuizGenerationConfig, QuestionType,
    QuizQuestion, TrueFalseQuestion
)

logger = logging.getLogger(__name__)


class TrueFalseGenerator(BaseQuestionGenerator):
    """Generates True/False questions"""
    
    @property
    def question_type(self) -> QuestionType:
        return QuestionType.TRUE_FALSE
    
    async def generate(
        self,
        config: QuizGenerationConfig,
        contexts: List[Dict],
        num_questions: int,
        existing_questions: List[QuizQuestion] = None
    ) -> List[TrueFalseQuestion]:
        """Generate True/False questions"""
        
        logger.info(f"🎯 Generating {num_questions} True/False questions at {config.difficulty.value} difficulty")
        
        modifiers = self.get_difficulty_modifiers(config)
        selected_contexts = self.select_contexts_for_difficulty(contexts, config, num_questions * 2)
        prompt = self.build_prompt(config, selected_contexts, num_questions, modifiers)
        
        try:
            response = await self._call_llm(prompt, config)
            questions = self.parse_response(response, config)
            
            valid_questions = [q for q in questions if self.validate_question(q, contexts)]
            unique_questions = self.deduplicate_questions(valid_questions, existing_questions or [])
            
            for q in unique_questions:
                q.points = self.calculate_points(config)
                q.estimated_time_seconds = self.estimate_time(config)
                q.bloom_level = self.assign_bloom_level(q.statement, config)
                q.difficulty = config.difficulty
            
            logger.info(f"✅ Generated {len(unique_questions)} valid True/False questions")
            return unique_questions[:num_questions]
        
        except Exception as e:
            logger.error(f"❌ True/False generation failed: {e}", exc_info=True)
            return []
    
    def build_prompt(
        self,
        config: QuizGenerationConfig,
        contexts: List[Dict],
        num_questions: int,
        difficulty_modifiers: Dict
    ) -> str:
        """Build True/False generation prompt"""
        
        context_text = self.format_contexts(contexts)
        statement_instructions = difficulty_modifiers.get('statement_instructions', '')
        true_ratio = difficulty_modifiers.get('true_ratio', 0.5)
        
        if config.language == "ar":
            prompt = f"""أنت خبير في إنشاء أسئلة صحيح/خطأ تعليمية.

📚 المحتوى المصدري:
{context_text}

📋 المهمة:
أنشئ {num_questions} جملة صحيح/خطأ بمستوى صعوبة: {config.difficulty.value}

{statement_instructions}

📊 متطلبات:
- نسبة الجمل الصحيحة: {true_ratio * 100:.0f}%
- كل جملة يجب أن تكون قابلة للإجابة من المحتوى
- اجعل الجمل واضحة ومباشرة

📊 صيغة الإخراج (JSON):
```json
{{
  "questions": [
    {{
      "statement": "الجملة",
      "correct_answer": true,
      "explanation": "شرح الإجابة"
    }}
  ]
}}
```
⚠️ مهم: أرجع JSON فقط."""
        else:
            prompt = f"""You are an expert in creating True/False educational questions.

📚 Source Content:
{context_text}

📋 Task:
Create {num_questions} True/False statements at {config.difficulty.value} difficulty level.

{statement_instructions}

📊 Requirements:
- True statements ratio: {true_ratio * 100:.0f}%
- Each statement must be answerable from the content
- Keep statements clear and direct

📊 Output Format (JSON):
```json
{{
  "questions": [
    {{
      "statement": "The statement",
      "correct_answer": true,
      "explanation": "Explanation"
    }}
  ]
}}
```
⚠️ Important: Return JSON only."""
        
        return prompt
    
    def parse_response(self, response: str, config: QuizGenerationConfig) -> List[TrueFalseQuestion]:
        """Parse LLM response into TrueFalseQuestion objects"""
        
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
                    tf_question = TrueFalseQuestion(
                        id=i,
                        question_text=q.get('statement', ''),
                        statement=q.get('statement', ''),
                        correct_answer=bool(q.get('correct_answer', True)),
                        explanation=q.get('explanation'),
                        hint=q.get('hint') if config.include_hints else None,
                        difficulty=config.difficulty,
                        source_chunk_ids=[]
                    )
                    questions.append(tf_question)
                
                except Exception as e:
                    logger.warning(f"Failed to parse question {i}: {e}")
                    continue
            
            return questions
        
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}")
            return []
    
    def validate_question(self, question: TrueFalseQuestion, contexts: List[Dict]) -> bool:
        """Validate True/False question"""
        
        if not super().validate_question(question, contexts):
            return False
        
        if not question.statement or len(question.statement) < 10:
            logger.warning("Statement too short")
            return False
        
        return True
