"""
Base Question Generator - Abstract base class for all question generators
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any
import logging
import random

from ..quiz_models import (
    QuizGenerationConfig, QuestionType, QuizDifficulty,
    QuizQuestion, BaseQuestion
)
from ..difficulty_adapter import difficulty_adapter

logger = logging.getLogger(__name__)


class BaseQuestionGenerator(ABC):
    """
    Abstract base class for question generators.
    
    Each question type (MCQ, True/False, etc.) implements this interface.
    """
    
    def __init__(self, llm_service, embedding_service):
        """
        Initialize with required services
        
        Args:
            llm_service: LLM service for question generation
            embedding_service: Embedding service for semantic operations
        """
        self.llm_service = llm_service
        self.embedding_service = embedding_service
        self.difficulty_adapter = difficulty_adapter
    
    @property
    @abstractmethod
    def question_type(self) -> QuestionType:
        """Return the question type this generator handles"""
        pass
    
    @abstractmethod
    async def generate(
        self,
        config: QuizGenerationConfig,
        contexts: List[Dict],
        num_questions: int,
        existing_questions: List[QuizQuestion] = None
    ) -> List[QuizQuestion]:
        """
        Generate questions of this type
        
        Args:
            config: Quiz configuration
            contexts: Retrieved context chunks from RAG
            num_questions: Number of questions to generate
            existing_questions: Already generated questions (to avoid duplicates)
        
        Returns:
            List of generated questions
        """
        pass
    
    @abstractmethod
    def build_prompt(
        self,
        config: QuizGenerationConfig,
        contexts: List[Dict],
        num_questions: int,
        difficulty_modifiers: Dict
    ) -> str:
        """
        Build the LLM prompt for question generation
        
        Args:
            config: Quiz configuration
            contexts: Context chunks
            num_questions: Number of questions
            difficulty_modifiers: Modifiers from difficulty adapter
        
        Returns:
            Formatted prompt string
        """
        pass
    
    @abstractmethod
    def parse_response(self, response: str, config: QuizGenerationConfig) -> List[QuizQuestion]:
        """
        Parse LLM response into question objects
        
        Args:
            response: Raw LLM response
            config: Quiz configuration
        
        Returns:
            List of parsed questions
        """
        pass
    
    def get_difficulty_modifiers(self, config: QuizGenerationConfig) -> Dict:
        """Get difficulty-specific modifiers for prompt building"""
        return self.difficulty_adapter.get_question_prompt_modifiers(
            difficulty=config.difficulty,
            question_type=self.question_type,
            language=config.language
        )
    
    def calculate_points(self, config: QuizGenerationConfig) -> float:
        """Calculate points for this question type at given difficulty"""
        return self.difficulty_adapter.calculate_points(
            question_type=self.question_type,
            difficulty=config.difficulty
        )
    
    def estimate_time(self, config: QuizGenerationConfig) -> int:
        """Estimate time in seconds for this question type"""
        return self.difficulty_adapter.estimate_time_seconds(
            question_type=self.question_type,
            difficulty=config.difficulty
        )
    
    def format_contexts(self, contexts: List[Dict], max_length: int = 8000) -> str:
        """
        Format contexts for inclusion in prompt
        
        Args:
            contexts: List of context chunks
            max_length: Maximum total character length
        
        Returns:
            Formatted context string
        """
        formatted_parts = []
        current_length = 0
        
        for i, ctx in enumerate(contexts, 1):
            chunk_text = ctx.get('chunk_text', '') or ctx.get('text', '')
            file_id = ctx.get('file_id', 'N/A')
            page = ctx.get('page_number', 'N/A')
            
            part = f"\n[مصدر {i}] (ملف {file_id}, صفحة {page}):\n{chunk_text}\n"
            
            if current_length + len(part) > max_length:
                break
            
            formatted_parts.append(part)
            current_length += len(part)
        
        return "".join(formatted_parts)
    
    def select_contexts_for_difficulty(
        self,
        contexts: List[Dict],
        config: QuizGenerationConfig,
        num_contexts: int = 5
    ) -> List[Dict]:
        """
        Select appropriate contexts based on difficulty level
        
        Easy: Select high-score, explicit content
        Medium: Mix of scores, paraphrased content
        Hard: Lower-score contexts requiring synthesis
        """
        if not contexts:
            return []
        
        # Sort by score
        sorted_contexts = sorted(
            contexts,
            key=lambda x: x.get('score', x.get('final_score', 0)),
            reverse=True
        )
        
        modifiers = self.get_difficulty_modifiers(config)
        context_selection = modifiers.get('context_selection', 'mixed')
        
        if context_selection == 'explicit':
            # Top scoring contexts (most relevant)
            return sorted_contexts[:num_contexts]
        elif context_selection == 'paraphrased':
            # Mix of high and medium scoring
            high = sorted_contexts[:num_contexts // 2]
            medium = sorted_contexts[num_contexts // 2:num_contexts]
            return high + medium
        elif context_selection == 'synthesized':
            # Spread across different sources for synthesis questions
            selected = []
            seen_files = set()
            for ctx in sorted_contexts:
                file_id = ctx.get('file_id')
                if file_id not in seen_files or len(selected) < num_contexts:
                    selected.append(ctx)
                    seen_files.add(file_id)
                if len(selected) >= num_contexts:
                    break
            return selected
        else:  # mixed
            return sorted_contexts[:num_contexts]
    
    def validate_question(self, question: QuizQuestion, contexts: List[Dict]) -> bool:
        """
        Validate that a question is properly formed and answerable
        
        Args:
            question: Question to validate
            contexts: Source contexts
        
        Returns:
            True if valid, False otherwise
        """
        # Basic validation
        if not question.question_text or len(question.question_text) < 10:
            logger.warning(f"Question text too short: {question.question_text}")
            return False
        
        # Type-specific validation (override in subclasses)
        return True
    
    def deduplicate_questions(
        self,
        new_questions: List[QuizQuestion],
        existing_questions: List[QuizQuestion]
    ) -> List[QuizQuestion]:
        """
        Remove questions that are too similar to existing ones
        
        Uses simple text similarity for now (can be enhanced with embeddings)
        """
        if not existing_questions:
            return new_questions
        
        existing_texts = {q.question_text.lower() for q in existing_questions}
        unique_questions = []
        
        for q in new_questions:
            q_text = q.question_text.lower()
            
            # Check for exact or near-duplicate
            is_duplicate = False
            for existing in existing_texts:
                # Simple word overlap check
                q_words = set(q_text.split())
                existing_words = set(existing.split())
                overlap = len(q_words & existing_words) / max(len(q_words), 1)
                
                if overlap > 0.8:  # 80% word overlap = duplicate
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_questions.append(q)
                existing_texts.add(q_text)
        
        return unique_questions
    
    def assign_bloom_level(self, question_text: str, config: QuizGenerationConfig) -> str:
        """Assign Bloom's Taxonomy level based on question verbs"""
        text_lower = question_text.lower()
        
        # Check for Bloom's verbs (Arabic or English)
        bloom_verbs = self.difficulty_adapter.bloom_verbs
        bloom_verbs_ar = self.difficulty_adapter.bloom_verbs_ar
        
        verbs_to_check = bloom_verbs_ar if config.language == "ar" else bloom_verbs
        
        for level, verbs in verbs_to_check.items():
            if any(verb in text_lower for verb in verbs):
                return level
        
        # Default based on difficulty
        default_levels = {
            QuizDifficulty.EASY: "remember",
            QuizDifficulty.MEDIUM: "understand",
            QuizDifficulty.HARD: "analyze"
        }
        return default_levels.get(config.difficulty, "understand")
    
    async def _call_llm(self, prompt: str, config: QuizGenerationConfig) -> str:
        """Call LLM service for generation"""
        try:
            # Use the injected llm_service directly
            # Call ollama or huggingface async methods
            if hasattr(self.llm_service, '_call_ollama_async'):
                result = await self.llm_service._call_ollama_async(prompt, None)
                return result.get('answer', '')
            elif hasattr(self.llm_service, '_call_huggingface_async'):
                result = await self.llm_service._call_huggingface_async(prompt, None)
                return result.get('answer', '')
            else:
                # Fallback: use generate_answer with empty contexts
                result = await self.llm_service.generate_answer(
                    question=prompt,
                    contexts=[],
                    conversation_memory=None
                )
                return result.get('answer', '')
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise
