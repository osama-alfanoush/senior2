"""
Quiz Service - Main orchestration service for quiz generation and evaluation
Integrates with existing RAG pipeline for context retrieval
"""
import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import asyncio
import random
import time
from sqlalchemy.orm import Session


from .quiz_models import (
    QuizGenerationConfig, QuizSubmission, QuizResult, GeneratedQuiz,
    QuestionType, QuizDifficulty, QuestionResult, QuizQuestion,
    MCQQuestion, TrueFalseQuestion, ShortAnswerQuestion, LongAnswerQuestion
)
from .difficulty_adapter import difficulty_adapter
from .question_generators.mcq_generator import MCQGenerator
from .question_generators.true_false_generator import TrueFalseGenerator
from .question_generators.qa_generator import QAGenerator
from .evaluators.qa_evaluator import QAEvaluator
from .evaluators.mcq_evaluator import MCQEvaluator
from .evaluators.feedback_generator import FeedbackGenerator


from services.unified_search_service import UnifiedSearchService
from services.embedding_service import EmbeddingService
from services.llm_service import LLMService


logger = logging.getLogger(__name__)



class QuizService:
    """
    Main Quiz Service
    
    Responsibilities:
    - Coordinate quiz generation across question types
    - Integrate with RAG pipeline for context retrieval
    - Handle quiz submission and grading
    - Generate results and feedback
    - Manage quiz persistence
    """
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.llm_service = LLMService()
        self.unified_search = UnifiedSearchService()
        
        self.generators = {
            QuestionType.MCQ: MCQGenerator(self.llm_service, self.embedding_service),
            QuestionType.MCQ_MULTI: MCQGenerator(self.llm_service, self.embedding_service),
            QuestionType.TRUE_FALSE: TrueFalseGenerator(self.llm_service, self.embedding_service),
            QuestionType.SHORT_ANSWER: QAGenerator(self.llm_service, self.embedding_service),
            QuestionType.LONG_ANSWER: QAGenerator(self.llm_service, self.embedding_service),
        }
        
        self.qa_evaluator = QAEvaluator(self.llm_service, self.embedding_service)
        self.mcq_evaluator = MCQEvaluator()
        self.feedback_generator = FeedbackGenerator(self.llm_service)
        
        logger.info("Quiz Service initialized with all generators and evaluators")
    
    async def generate_quiz(
        self,
        config: QuizGenerationConfig,
        user_id: int,
        db: Session = None
    ) -> GeneratedQuiz:
        """
        Generate a complete quiz based on configuration
        
        Args:
            config: Quiz generation configuration
            user_id: User creating the quiz
            db: Database session for persistence (optional)
        
        Returns:
            GeneratedQuiz object with all questions
        """
        start_time = datetime.now()
        logger.info(f"\n{'='*80}")
        logger.info(f"🎯 QUIZ GENERATION STARTED")
        logger.info(f"{'='*80}")
        logger.info(f"Topic: {config.topic}")
        logger.info(f"Difficulty: {config.difficulty.value}, Type: {config.quiz_type.value}")
        logger.info(f"Questions: {config.num_questions}, Language: {config.language}")
        logger.info(f"Course ID: {config.course_id}, File ID: {config.file_id}")
        logger.info(f"User ID: {user_id}")
        logger.info(f"{'='*80}\n")
        
        try:
            # Step 1: Retrieve contexts
            logger.info("📚 STEP 1: Retrieving contexts from RAG...")
            contexts = await self._retrieve_contexts(config)
            logger.info(f"✅ Retrieved {len(contexts)} context chunks")
            
            if not contexts:
                logger.error("❌ No relevant content found for quiz generation")
                raise ValueError("No relevant content found for quiz generation. Please ensure the course has uploaded files.")
            
            # Log sample contexts
            logger.info(f"📄 Sample contexts (first 3):")
            for i, ctx in enumerate(contexts[:3], 1):
                text_preview = ctx.get('chunk_text', '')[:100]
                logger.info(f"   {i}. {text_preview}...")
            
            # Step 2: Get question distribution
            distribution = config.question_distribution or config.get_default_distribution()
            logger.info(f"\n📊 STEP 2: Question distribution: {distribution}")
            
            all_questions: List[QuizQuestion] = []
            
            # Step 3: Generate questions by type
            logger.info(f"\n🎲 STEP 3: Generating questions...")
            for question_type_str, count in distribution.items():
                if count <= 0:
                    continue
                
                try:
                    question_type = QuestionType(question_type_str)
                except ValueError:
                    logger.warning(f"⚠️ Invalid question type: {question_type_str}, skipping")
                    continue
                
                generator = self.generators.get(question_type)
                if not generator:
                    logger.warning(f"⚠️ No generator for {question_type}, skipping")
                    continue
                
                logger.info(f"\n   📝 Generating {count} {question_type.value} questions...")
                
                try:
                    if question_type in [QuestionType.SHORT_ANSWER, QuestionType.LONG_ANSWER]:
                        if isinstance(generator, QAGenerator):
                            questions = await generator.generate(
                                config=config,
                                contexts=contexts,
                                num_questions=count,
                                existing_questions=all_questions,
                                question_type=question_type
                            )
                        else:
                            continue
                    else:
                        questions = await generator.generate(
                            config=config,
                            contexts=contexts,
                            num_questions=count,
                            existing_questions=all_questions
                        )
                    
                    logger.info(f"   ✅ Generated {len(questions)} {question_type.value} questions")
                    all_questions.extend(questions)
                    
                except Exception as gen_error:
                    logger.error(f"   ❌ Failed to generate {question_type.value} questions: {gen_error}", exc_info=True)
                    # Continue with other question types
                    continue
            
            if not all_questions:
                logger.error("❌ No questions were generated!")
                raise ValueError("Failed to generate any questions. Please try with different settings or check if course content is available.")
            
            # Step 4: Assign IDs
            logger.info(f"\n🔢 STEP 4: Assigning question IDs...")
            for i, q in enumerate(all_questions, 1):
                q.id = i
            
            # Step 5: Shuffle if requested
            if config.shuffle_questions:
                logger.info(f"🔀 STEP 5: Shuffling questions...")
                random.shuffle(all_questions)
                for i, q in enumerate(all_questions, 1):
                    q.id = i
            
            # Step 6: Calculate totals
            total_points = sum(q.points for q in all_questions)
            estimated_time = sum(q.estimated_time_seconds for q in all_questions) // 60
            
            logger.info(f"\n📈 STEP 6: Quiz statistics:")
            logger.info(f"   Total questions: {len(all_questions)}")
            logger.info(f"   Total points: {total_points}")
            logger.info(f"   Estimated time: {estimated_time} minutes")
            
            # Step 7: Create quiz object
            quiz = GeneratedQuiz(
                id=self._generate_quiz_id(),
                title=self._generate_title(config),
                description=self._generate_description(config),
                config=config,
                questions=all_questions,
                total_points=total_points,
                estimated_time_minutes=max(estimated_time, config.time_limit_minutes or estimated_time),
                created_at=start_time
            )
            
            # Step 8: Save to database (optional)
            if db:
                logger.info(f"\n💾 STEP 8: Saving quiz to database...")
                try:
                    await self._save_quiz(db, quiz, user_id)
                    logger.info(f"✅ Quiz {quiz.id} saved successfully")
                except Exception as save_error:
                    logger.warning(f"⚠️ Failed to save quiz to database: {save_error}")
                    logger.warning("⚠️ Quiz generated but not persisted - continuing anyway")
                    # Don't raise - quiz was generated successfully
            else:
                logger.info(f"\n💡 No database session provided - quiz not persisted")
            
            generation_time = (datetime.now() - start_time).total_seconds()
            logger.info(f"\n{'='*80}")
            logger.info(f"✅ QUIZ GENERATION COMPLETED in {generation_time:.2f}s")
            logger.info(f"{'='*80}\n")
            
            return quiz
        
        except Exception as e:
            logger.error(f"\n{'='*80}")
            logger.error(f"❌ QUIZ GENERATION FAILED")
            logger.error(f"{'='*80}")
            logger.error(f"Error: {str(e)}", exc_info=True)
            logger.error(f"{'='*80}\n")
            raise
    
    async def _retrieve_contexts(self, config: QuizGenerationConfig) -> List[Dict]:
        """Retrieve relevant contexts using RAG pipeline"""
        
        logger.info(f"🔍 Retrieving contexts for: {config.topic}")
        logger.info(f"   Course ID: {config.course_id}")
        logger.info(f"   File ID: {config.file_id}")
        logger.info(f"   Num questions: {config.num_questions}")
        
        search_query = config.topic
        
        if config.chapter:
            search_query += f" {config.chapter}"
            logger.info(f"   Added chapter: {config.chapter}")
        
        search_config = {
            'include_text': True,
            'include_full_pages': False,
            'include_figures': False,
            'text_top_k': config.num_questions * 3,
            'relevance_threshold': 0.5
        }
        
        logger.info(f"   Search config: text_top_k={search_config['text_top_k']}, threshold={search_config['relevance_threshold']}")
        
        try:
            logger.info(f"🔎 Calling unified_search.search_all()...")
            logger.info(f"   Query: {search_query[:100]}")
            logger.info(f"   Course ID: {config.course_id}")
            
            result = await self.unified_search.search_all(
                query=search_query,
                course_id=str(config.course_id),
                search_config=search_config
            )
            
            logger.info(f"✅ Search completed")
            logger.info(f"   Result keys: {list(result.keys()) if result else 'None'}")
            
            contexts = result.get('text_results', [])
            logger.info(f"📝 Got {len(contexts)} context chunks from search")
            
            # Filter by file_id if specified
            if config.file_id:
                before = len(contexts)
                contexts = [
                    ctx for ctx in contexts
                    if ctx.get('file_id') == config.file_id
                ]
                logger.info(f"   Filtered by file_id={config.file_id}: {before} → {len(contexts)}")
            
            # Filter by excluded topics
            if config.exclude_topics:
                before = len(contexts)
                contexts = [
                    ctx for ctx in contexts
                    if not any(
                        topic.lower() in (ctx.get('chunk_text', '') or ctx.get('text', '')).lower()
                        for topic in config.exclude_topics
                    )
                ]
                logger.info(f"   Filtered by exclude_topics: {before} → {len(contexts)}")
            
            logger.info(f"🎯 Final context count: {len(contexts)}")
            
            if not contexts:
                logger.error("❌ No contexts retrieved! Cannot generate quiz.")
                logger.error(f"   Debug info:")
                logger.error(f"   - Course ID: {config.course_id}")
                logger.error(f"   - Query: {search_query}")
                logger.error(f"   - File ID filter: {config.file_id}")
            
            return contexts
        
        except Exception as e:
            logger.error(f"❌ Context retrieval failed: {e}", exc_info=True)
            return []
    
    async def evaluate_submission(
        self,
        submission: QuizSubmission,
        quiz: GeneratedQuiz,
        db: Session = None
    ) -> QuizResult:
        """Evaluate a student's quiz submission"""
        start_time = datetime.now()
        logger.info(f"Evaluating submission for quiz {quiz.id}")
        
        question_results: List[QuestionResult] = []
        questions_by_id = {q.id: q for q in quiz.questions}
        
        for question_id, student_answer in submission.answers.items():
            question_id = int(question_id)
            question = questions_by_id.get(question_id)
            
            if not question:
                logger.warning(f"Question {question_id} not found in quiz")
                continue
            
            result = await self._evaluate_question(question, student_answer, quiz.config)
            question_results.append(result)
        
        total_score = sum(r.points_earned for r in question_results)
        max_score = sum(r.points_possible for r in question_results)
        percentage = (total_score / max_score * 100) if max_score > 0 else 0
        
        by_type = self._calculate_breakdown_by_type(question_results)
        by_difficulty = self._calculate_breakdown_by_difficulty(question_results, quiz)
        by_bloom = self._calculate_breakdown_by_bloom(question_results, quiz)
        
        grade = self._calculate_grade(percentage)
        passed = percentage >= (quiz.config.target_pass_rate * 100)
        
        strengths, improvements, recommendations = await self.feedback_generator.generate_overall_feedback(
            question_results, quiz.config
        )
        
        result = QuizResult(
            quiz_id=quiz.id,
            attempt_id=self._generate_attempt_id(),
            user_id=submission.user_id,
            total_score=total_score,
            max_score=max_score,
            percentage=round(percentage, 1),
            grade=grade,
            passed=passed,
            question_results=question_results,
            by_question_type=by_type,
            by_difficulty=by_difficulty,
            by_bloom_level=by_bloom,
            time_spent_seconds=submission.time_spent_seconds or 0,
            avg_time_per_question=(submission.time_spent_seconds or 0) / max(len(question_results), 1),
            strengths=strengths,
            areas_for_improvement=improvements,
            recommended_topics=recommendations,
            submitted_at=submission.submitted_at,
            evaluated_at=datetime.now()
        )
        
        if db:
            try:
                await self._save_result(db, result)
            except Exception as save_error:
                logger.warning(f"⚠️ Failed to save result to database: {save_error}")
        
        logger.info(f"Evaluation complete: {percentage:.1f}% ({grade})")
        return result
    
    async def _evaluate_question(
        self,
        question: QuizQuestion,
        student_answer: any,
        config: QuizGenerationConfig
    ) -> QuestionResult:
        """Route question to appropriate evaluator"""
        
        q_type = question.question_type
        
        if q_type in [QuestionType.MCQ, QuestionType.MCQ_MULTI]:
            return self.mcq_evaluator.evaluate(question, student_answer)
        
        elif q_type == QuestionType.TRUE_FALSE:
            return self._evaluate_true_false(question, student_answer)
        
        elif q_type in [QuestionType.SHORT_ANSWER, QuestionType.LONG_ANSWER]:
            return await self.qa_evaluator.evaluate(
                question, str(student_answer), []
            )
        
        else:
            logger.warning(f"Unknown question type: {q_type}")
            return QuestionResult(
                question_id=question.id,
                question_type=q_type,
                student_answer=student_answer,
                correct_answer=None,
                is_correct=False,
                points_earned=0,
                points_possible=question.points,
                feedback="نوع السؤال غير مدعوم"
            )
    
    def _evaluate_true_false(self, question: TrueFalseQuestion, student_answer) -> QuestionResult:
        """Evaluate True/False answer"""
        if isinstance(student_answer, str):
            student_bool = student_answer.lower() in ['true', 'صح', 'نعم', '1', 'yes']
        else:
            student_bool = bool(student_answer)
        
        is_correct = student_bool == question.correct_answer
        
        return QuestionResult(
            question_id=question.id,
            question_type=question.question_type,
            student_answer=student_answer,
            correct_answer=question.correct_answer,
            is_correct=is_correct,
            points_earned=question.points if is_correct else 0,
            points_possible=question.points,
            feedback=question.explanation if not is_correct else "إجابة صحيحة!",
            explanation=question.explanation
        )
    
    def _calculate_breakdown_by_type(self, results: List[QuestionResult]) -> Dict:
        """Calculate score breakdown by question type"""
        breakdown = {}
        
        for r in results:
            q_type = r.question_type.value
            if q_type not in breakdown:
                breakdown[q_type] = {'correct': 0, 'total': 0, 'points': 0, 'max_points': 0}
            
            breakdown[q_type]['total'] += 1
            breakdown[q_type]['max_points'] += r.points_possible
            breakdown[q_type]['points'] += r.points_earned
            if r.is_correct:
                breakdown[q_type]['correct'] += 1
        
        for q_type in breakdown:
            total = breakdown[q_type]['total']
            if total > 0:
                breakdown[q_type]['percentage'] = breakdown[q_type]['correct'] / total * 100
            else:
                breakdown[q_type]['percentage'] = 0
        
        return breakdown
    
    def _calculate_breakdown_by_difficulty(self, results: List[QuestionResult], quiz: GeneratedQuiz) -> Dict:
        """Calculate score breakdown by difficulty"""
        questions_by_id = {q.id: q for q in quiz.questions}
        
        breakdown = {}
        for r in results:
            question = questions_by_id.get(r.question_id)
            if not question:
                continue
            
            difficulty = question.difficulty.value
            if difficulty not in breakdown:
                breakdown[difficulty] = {'correct': 0, 'total': 0, 'percentage': 0}
            
            breakdown[difficulty]['total'] += 1
            if r.is_correct:
                breakdown[difficulty]['correct'] += 1
        
        for diff in breakdown:
            total = breakdown[diff]['total']
            if total > 0:
                breakdown[diff]['percentage'] = breakdown[diff]['correct'] / total * 100
        
        return breakdown
    
    def _calculate_breakdown_by_bloom(self, results: List[QuestionResult], quiz: GeneratedQuiz) -> Dict:
        """Calculate score breakdown by Bloom's level"""
        questions_by_id = {q.id: q for q in quiz.questions}
        
        breakdown = {}
        for r in results:
            question = questions_by_id.get(r.question_id)
            if not question or not question.bloom_level:
                continue
            
            bloom = question.bloom_level
            if bloom not in breakdown:
                breakdown[bloom] = {'correct': 0, 'total': 0, 'percentage': 0}
            
            breakdown[bloom]['total'] += 1
            if r.is_correct:
                breakdown[bloom]['correct'] += 1
        
        for bloom in breakdown:
            total = breakdown[bloom]['total']
            if total > 0:
                breakdown[bloom]['percentage'] = breakdown[bloom]['correct'] / total * 100
        
        return breakdown
    
    def _calculate_grade(self, percentage: float) -> str:
        """Calculate letter grade from percentage"""
        if percentage >= 90:
            return 'A'
        elif percentage >= 80:
            return 'B'
        elif percentage >= 70:
            return 'C'
        elif percentage >= 60:
            return 'D'
        else:
            return 'F'
    
    def _generate_quiz_id(self) -> int:
        """Generate unique quiz ID"""
        return int(time.time() * 1000) % 1000000000
    
    def _generate_attempt_id(self) -> int:
        """Generate unique attempt ID"""
        return int(time.time() * 1000) % 1000000000
    
    def _generate_title(self, config: QuizGenerationConfig) -> str:
        """Generate quiz title from config"""
        difficulty_ar = {
            'easy': 'سهل',
            'medium': 'متوسط',
            'hard': 'صعب',
            'adaptive': 'تكيفي'
        }
        diff = difficulty_ar.get(config.difficulty.value, config.difficulty.value)
        return f"اختبار: {config.topic[:50]} ({diff})"
    
    def _generate_description(self, config: QuizGenerationConfig) -> str:
        """Generate quiz description"""
        return f"اختبار يحتوي على {config.num_questions} سؤال حول موضوع: {config.topic}"
    
    async def _save_quiz(self, db: Session, quiz: GeneratedQuiz, user_id: int):
        """Save quiz to database (optional - gracefully handles missing dependencies)"""
        if not db:
            logger.warning("⚠️ No database session provided, skipping quiz persistence")
            return
        
        try:
            from database.quiz_models import QuizDB, QuizQuestionDB
            
            quiz_db = QuizDB(
                id=quiz.id,
                title=quiz.title,
                description=quiz.description,
                course_id=quiz.config.course_id,
                file_id=quiz.config.file_id,
                user_id=user_id,
                difficulty=quiz.config.difficulty,
                quiz_type=quiz.config.quiz_type,
                language=quiz.config.language,
                total_points=quiz.total_points,
                estimated_time_minutes=quiz.estimated_time_minutes,
                time_limit_minutes=quiz.config.time_limit_minutes,
                config=quiz.config.model_dump()
            )
            
            db.add(quiz_db)
            db.flush()
            
            for q in quiz.questions:
                question_db = QuizQuestionDB(
                    quiz_id=quiz.id,
                    question_number=q.id,
                    question_type=q.question_type.value,
                    question_text=q.question_text,
                    options=self._serialize_options(q),
                    correct_answer=getattr(q, 'correct_answer', None),
                    correct_answers=getattr(q, 'correct_answers', None),
                    explanation=q.explanation,
                    hint=q.hint,
                    difficulty=q.difficulty.value,
                    bloom_level=q.bloom_level,
                    points=q.points,
                    estimated_time_seconds=q.estimated_time_seconds,
                    source_chunk_ids=q.source_chunk_ids,
                    tags=q.tags
                )
                db.add(question_db)
            
            db.commit()
            logger.info(f"Quiz {quiz.id} saved to database")
            
        except ModuleNotFoundError as e:
            logger.warning(f"⚠️ Database models not available: {e}")
            logger.warning("⚠️ Quiz generated but not persisted to database")
            # Don't raise - allow quiz to be returned even if save fails
        except Exception as e:
            if db:
                db.rollback()
            logger.error(f"Failed to save quiz: {e}", exc_info=True)
            logger.warning("⚠️ Quiz generated but not persisted to database")
            # Don't raise - allow quiz to be returned even if save fails
    
    def _serialize_options(self, question):
        """Serialize question options to JSON"""
        if hasattr(question, 'options') and question.options:
            return [opt.model_dump() for opt in question.options]
        return None
    
    async def _save_result(self, db: Session, result: QuizResult):
        """Save quiz result to database (optional)"""
        if not db:
            return
        
        try:
            from database.quiz_models import QuizAttemptDB, QuestionResponseDB
            
            attempt_db = QuizAttemptDB(
                id=result.attempt_id,
                quiz_id=result.quiz_id,
                user_id=result.user_id,
                total_score=result.total_score,
                max_score=result.max_score,
                percentage=result.percentage,
                grade=result.grade,
                passed=result.passed,
                time_spent_seconds=result.time_spent_seconds,
                by_question_type=result.by_question_type,
                by_difficulty=result.by_difficulty,
                by_bloom_level=result.by_bloom_level,
                strengths=result.strengths,
                areas_for_improvement=result.areas_for_improvement,
                recommended_topics=result.recommended_topics,
                submitted_at=result.submitted_at,
                evaluated_at=result.evaluated_at
            )
            
            db.add(attempt_db)
            db.flush()
            
            for qr in result.question_results:
                response_db = QuestionResponseDB(
                    attempt_id=result.attempt_id,
                    question_id=qr.question_id,
                    student_answer=str(qr.student_answer),
                    is_correct=qr.is_correct,
                    points_earned=qr.points_earned,
                    points_possible=qr.points_possible,
                    feedback=qr.feedback,
                    explanation=qr.explanation
                )
                db.add(response_db)
            
            db.commit()
            logger.info(f"Quiz result {result.attempt_id} saved to database")
            
        except ModuleNotFoundError as e:
            logger.warning(f"⚠️ Database models not available: {e}")
        except Exception as e:
            if db:
                db.rollback()
            logger.error(f"Failed to save quiz result: {e}", exc_info=True)



quiz_service = QuizService()
