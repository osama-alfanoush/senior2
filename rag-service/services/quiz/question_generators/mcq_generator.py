"""
MCQ Question Generator - Generates multiple choice questions
"""
import json
import re
import logging
from typing import List, Dict, Optional
import random

from .base_generator import BaseQuestionGenerator
from ..quiz_models import (
    QuizGenerationConfig, QuestionType, QuizDifficulty,
    QuizQuestion, MCQQuestion, MCQOption
)

logger = logging.getLogger(__name__)


class MCQGenerator(BaseQuestionGenerator):
    """
    Generates Multiple Choice Questions with difficulty-appropriate distractors.
    
    Features:
    - Bloom's Taxonomy aligned questions
    - Plausible distractors based on difficulty
    - Option shuffling
    - Duplicate detection
    """
    
    @property
    def question_type(self) -> QuestionType:
        return QuestionType.MCQ
    
    async def generate(
        self,
        config: QuizGenerationConfig,
        contexts: List[Dict],
        num_questions: int,
        existing_questions: List[QuizQuestion] = None
    ) -> List[MCQQuestion]:
        """Generate MCQ questions"""
        
        logger.info(f"Generating {num_questions} MCQ questions at {config.difficulty.value} difficulty")
        
        modifiers = self.get_difficulty_modifiers(config)
        
        selected_contexts = self.select_contexts_for_difficulty(
            contexts, config, num_questions * 2
        )
        
        prompt = self.build_prompt(config, selected_contexts, num_questions, modifiers)
        
        try:
            # Call LLM
            response = await self._call_llm(prompt, config)
            
            # Log response details
            logger.info(f"📝 Raw LLM Response length: {len(response) if response else 0}")
            if response:
                logger.info(f"📝 First 500 chars: {response[:500]}")
            else:
                logger.error("❌ LLM returned empty response")
            
            if not response:
                logger.error("Empty response from LLM")
                return []
            
            questions = self.parse_response(response, config)
            
            if questions is None:
                logger.error("parse_response returned None instead of list")
                questions = []
            
            if not questions:
                logger.warning("No questions were parsed from LLM response")
                logger.debug(f"LLM Response (first 1000 chars): {response[:1000]}")
                return []
            
            valid_questions = [q for q in questions if self.validate_question(q, contexts)]
            unique_questions = self.deduplicate_questions(valid_questions, existing_questions or [])
            
            for q in unique_questions:
                q.points = self.calculate_points(config)
                q.estimated_time_seconds = self.estimate_time(config)
                q.bloom_level = self.assign_bloom_level(q.question_text, config)
                q.difficulty = config.difficulty
                
                if config.shuffle_options:
                    q = self._shuffle_options(q)
            
            logger.info(f"Generated {len(unique_questions)} valid MCQ questions")
            return unique_questions[:num_questions]
        
        except Exception as e:
            logger.error(f"MCQ generation failed: {e}", exc_info=True)
            return []
    
    async def _call_llm(self, prompt: str, config: QuizGenerationConfig) -> str:
        """Call LLM service to generate questions"""
        try:
            logger.info(f"🤖 Calling LLM for MCQ generation...")
            
            # Call the LLM with appropriate parameters
            response = await self.llm_service.generate(
                prompt=prompt,
                temperature=0.7,
                max_tokens=3000,
                top_p=0.9,
                top_k=40
            )
            
            # Log response info
            logger.info(f"📝 LLM Response received: {len(response) if response else 0} chars")
            
            if not response or not response.strip():
                logger.error("❌ LLM returned empty response")
                return ""
            
            return response.strip()
            
        except Exception as e:
            logger.error(f"❌ LLM call failed: {e}", exc_info=True)
            return ""
    
    def build_prompt(
        self,
        config: QuizGenerationConfig,
        contexts: List[Dict],
        num_questions: int,
        difficulty_modifiers: Dict
    ) -> str:
        """Build MCQ generation prompt"""
        
        context_text = self.format_contexts(contexts)
        bloom_verbs = ", ".join(difficulty_modifiers.get('bloom_verbs', [])[:10])
        distractor_instructions = difficulty_modifiers.get('distractor_instructions', '')
        num_options = difficulty_modifiers.get('num_options', 4)
        
        if config.language == "ar":
            prompt = f"""أنت خبير في إنشاء أسئلة اختيار من متعدد. أنشئ {num_questions} سؤال من المحتوى التالي.

المحتوى:
{context_text}

الصعوبة: {config.difficulty.value}
عدد الخيارات: {num_options}

{distractor_instructions}

تنسيق الإخراج - أرجع فقط JSON صحيح بهذا الشكل بالضبط:

{{
  "questions": [
    {{
      "question_text": "السؤال هنا",
      "options": [
        {{"id": "a", "text": "الخيار أ"}},
        {{"id": "b", "text": "الخيار ب"}},
        {{"id": "c", "text": "الخيار ج"}},
        {{"id": "d", "text": "الخيار د"}}
      ],
      "correct_answer": "a",
      "explanation": "الشرح"
    }}
  ]
}}

قواعد صارمة:
1. أرجع JSON فقط بدون نص قبله أو بعده
2. استخدم علامات اقتباس مزدوجة فقط
3. لا تضع فاصلة بعد آخر عنصر
4. تأكد من {num_questions} أسئلة كاملة
5. كل سؤال له {num_options} خيارات
6. لا تستخدم أي نص خارج JSON (لا ```json ولا أي شيء آخر)"""
        else:
            prompt = f"""You are an expert quiz creator. Create {num_questions} multiple choice questions from the following content.

Content:
{context_text}

Difficulty: {config.difficulty.value}
Number of options: {num_options}

{distractor_instructions}

Output format - Return ONLY valid JSON exactly like this:

{{
  "questions": [
    {{
      "question_text": "Question here",
      "options": [
        {{"id": "a", "text": "Option A"}},
        {{"id": "b", "text": "Option B"}},
        {{"id": "c", "text": "Option C"}},
        {{"id": "d", "text": "Option D"}}
      ],
      "correct_answer": "a",
      "explanation": "Explanation"
    }}
  ]
}}

Strict rules:
1. Return JSON only without any text before or after
2. Use double quotes only
3. No trailing comma after last element
4. Ensure {num_questions} complete questions
5. Each question has {num_options} options
6. Do NOT use ```json or any markdown - pure JSON only"""
        
        return prompt
    
    def parse_response(self, response: str, config: QuizGenerationConfig) -> List[MCQQuestion]:
        """Parse LLM response into MCQQuestion objects with robust JSON extraction and cleanup."""
        
        questions: List[MCQQuestion] = []
        
        if not response or not response.strip():
            logger.error("Empty response from LLM")
            return []
        
        try:
            # Clean markdown formatting
            cleaned = re.sub(r'```json\s*', '', response, flags=re.IGNORECASE)
            cleaned = re.sub(r'```\s*', '', cleaned)
            cleaned = cleaned.strip()
            
            # Extract JSON object
            json_match = re.search(r'\{[\s\S]*\}', cleaned)
            if not json_match:
                logger.error("No JSON object found in LLM response")
                logger.debug(f"Response preview: {response[:500]}")
                return self._extract_questions_with_regex(response, config)
            
            json_text = json_match.group()
            
            # Clean up common JSON issues
            json_text = re.sub(r',(\s*[}\]])', r'\1', json_text)
            json_text = re.sub(r'([}\]])(\s*)(["\w{])', r'\1,\2\3', json_text)
            
            try:
                data = json.loads(json_text)
            except json.JSONDecodeError as e:
                logger.warning(f"Initial JSON parse failed: {e}. Attempting aggressive cleanup")
                
                # Aggressive cleanup
                json_text = re.sub(r"'", '"', json_text)
                json_text = re.sub(r',\s*}', '}', json_text)
                json_text = re.sub(r',\s*]', ']', json_text)
                
                try:
                    data = json.loads(json_text)
                except json.JSONDecodeError as e2:
                    logger.error(f"Failed to parse JSON after cleanup: {e2}")
                    logger.debug(f"Cleaned JSON (first 1000 chars): {json_text[:1000]}")
                    
                    fallback_questions = self._extract_questions_with_regex(response, config)
                    if fallback_questions:
                        logger.info(f"Extracted {len(fallback_questions)} questions using regex fallback")
                        return fallback_questions
                    
                    return []
            
            raw_questions = data.get('questions', [])
            if not raw_questions:
                logger.error("No 'questions' key found in parsed JSON")
                logger.debug(f"Parsed data keys: {list(data.keys())}")
                return self._extract_questions_with_regex(response, config)
            
            for i, q in enumerate(raw_questions, 1):
                try:
                    options: List[MCQOption] = []
                    correct_answer = str(q.get('correct_answer', 'a')).lower()
                    
                    for opt in q.get('options', []):
                        opt_id = str(opt.get('id', '')).lower()
                        options.append(MCQOption(
                            id=opt_id,
                            text=opt.get('text', ''),
                            is_correct=(opt_id == correct_answer)
                        ))
                    
                    if not q.get('question_text') or len(options) < 3:
                        logger.warning(f"Question {i} missing required fields, skipping")
                        continue
                    
                    mcq = MCQQuestion(
                        id=i,
                        question_text=q.get('question_text', ''),
                        options=options,
                        correct_answer=correct_answer,
                        explanation=q.get('explanation'),
                        hint=q.get('hint') if config.include_hints else None,
                        difficulty=config.difficulty,
                        source_chunk_ids=[]
                    )
                    questions.append(mcq)
                    
                except Exception as exc:
                    logger.warning(f"Failed to parse question {i}: {exc}", exc_info=True)
                    continue
            
            logger.info(f"Successfully parsed {len(questions)} questions from LLM response")
            return questions
            
        except Exception as e:
            logger.error(f"Unexpected error in parse_response: {e}", exc_info=True)
            return self._extract_questions_with_regex(response, config)
    
    def _extract_questions_with_regex(self, response: str, config: QuizGenerationConfig) -> List[MCQQuestion]:
        """Fallback: Extract questions using regex patterns when JSON parsing fails"""
        
        questions: List[MCQQuestion] = []
        
        try:
            question_blocks = re.findall(
                r'"question_text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,?\s*"options"\s*:\s*\[(.*?)\]\s*,?\s*"correct_answer"\s*:\s*"([a-e])"\s*,?\s*"explanation"\s*:\s*"((?:[^"\\]|\\.)*)"',
                response,
                re.DOTALL
            )
            
            for i, (q_text, opts_block, correct, explanation) in enumerate(question_blocks, 1):
                try:
                    option_matches = re.findall(
                        r'\{\s*"id"\s*:\s*"([a-e])"\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}',
                        opts_block
                    )
                    
                    options = []
                    for opt_id, opt_text in option_matches:
                        opt_text_clean = opt_text.replace('\\"', '"').replace('\\n', ' ')
                        options.append(MCQOption(
                            id=opt_id.lower(),
                            text=opt_text_clean,
                            is_correct=(opt_id.lower() == correct.lower())
                        ))
                    
                    if len(options) < 3:
                        logger.warning(f"Regex: Question {i} has only {len(options)} options, skipping")
                        continue
                    
                    q_text_clean = q_text.replace('\\"', '"').replace('\\n', ' ')
                    explanation_clean = explanation.replace('\\"', '"').replace('\\n', ' ')
                    
                    mcq = MCQQuestion(
                        id=i,
                        question_text=q_text_clean,
                        options=options,
                        correct_answer=correct.lower(),
                        explanation=explanation_clean if explanation_clean else None,
                        hint=None,
                        difficulty=config.difficulty,
                        source_chunk_ids=[]
                    )
                    questions.append(mcq)
                    
                except Exception as exc:
                    logger.warning(f"Regex extraction failed for question {i}: {exc}")
                    continue
            
            if questions:
                logger.info(f"Regex fallback extracted {len(questions)} questions")
            
            return questions
            
        except Exception as e:
            logger.error(f"Regex fallback extraction failed: {e}")
            return []
    
    def validate_question(self, question: MCQQuestion, contexts: List[Dict]) -> bool:
        """Validate MCQ question"""
        
        if not super().validate_question(question, contexts):
            return False
        
        if len(question.options) < 3:
            logger.warning(f"Too few options: {len(question.options)}")
            return False
        
        correct_count = sum(1 for opt in question.options if opt.is_correct)
        if correct_count != 1:
            logger.warning(f"Invalid correct answer count: {correct_count}")
            return False
        
        option_ids = {opt.id for opt in question.options}
        if question.correct_answer not in option_ids:
            logger.warning(f"Correct answer '{question.correct_answer}' not in options")
            return False
        
        if any(len(opt.text.strip()) < 2 for opt in question.options):
            logger.warning("Empty or too short option found")
            return False
        
        return True
    
    def _shuffle_options(self, question: MCQQuestion) -> MCQQuestion:
        """Shuffle options while maintaining correct answer tracking"""
        
        shuffled = question.options.copy()
        random.shuffle(shuffled)
        
        new_ids = ['a', 'b', 'c', 'd', 'e'][:len(shuffled)]
        new_correct = None
        
        for i, opt in enumerate(shuffled):
            if opt.is_correct:
                new_correct = new_ids[i]
            opt.id = new_ids[i]
        
        question.options = shuffled
        question.correct_answer = new_correct
        
        return question
