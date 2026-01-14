"""
Quiz API Routes - Endpoints for quiz generation, submission, and results
"""
from fastapi import APIRouter, HTTPException, Query, Depends
from sqlalchemy.orm import Session
from typing import Optional, List
import logging

from services.quiz.quiz_models import (
    QuizGenerationConfig, QuizSubmission, QuizResult,
    GeneratedQuiz, QuestionType, QuizDifficulty, QuizType,
    SingleAnswerEvaluation
)
from services.quiz.quiz_service import quiz_service
from database.session import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/quiz", tags=["Quiz Generation & Evaluation"])


# ==================== SPECIFIC ROUTES FIRST ====================

@router.post("/generate", response_model=dict)
async def generate_quiz_legacy(
    course_id: int = Query(...),
    question: str = Query(...),
    num_questions: int = Query(10),
    top_k: int = Query(5),
    quiz_type: str = Query("mixed"),
    user_id: int = Query(...),
    file_id: Optional[int] = Query(None),
    difficulty: str = Query("medium"),
    language: str = Query("ar"),
    db: Session = Depends(get_db),
):
    """
    Generate quiz with query parameters (legacy endpoint for backward compatibility)
    """
    try:
        logger.info(f"🎯 Legacy quiz generation: {quiz_type} with {num_questions} questions")
        logger.info(f"   Course: {course_id}, User: {user_id}, File: {file_id}")
        logger.info(f"   Question/Topic: {question}")
        
        # Convert query params to config
        config = QuizGenerationConfig(
            topic=question,
            course_id=course_id,
            difficulty=QuizDifficulty(difficulty),
            quiz_type=QuizType(quiz_type),
            num_questions=num_questions,
            file_id=file_id,
            language=language,
            include_explanations=True,
            shuffle_questions=True,
        )
        
        # Generate quiz
        quiz = await quiz_service.generate_quiz(config, user_id, db)
        
        # Return in legacy format
        quiz_dict = quiz.model_dump()
        
        # Transform to old format for compatibility
        legacy_questions = []
        for q in quiz_dict.get('questions', []):
            if q['question_type'] in ['mcq', 'mcq_multi']:
                options = q.get('options', [])
                legacy_q = {
                    'question': q['question_text'],
                    'options': {
                        'a': options[0]['text'] if len(options) > 0 else '',
                        'b': options[1]['text'] if len(options) > 1 else '',
                        'c': options[2]['text'] if len(options) > 2 else '',
                        'd': options[3]['text'] if len(options) > 3 else '',
                    },
                    'correct_answer': q.get('correct_answer', 'a'),
                    'explanation': q.get('explanation', ''),
                }
                legacy_questions.append(legacy_q)
            elif q['question_type'] == 'true_false':
                legacy_q = {
                    'question': q['question_text'],
                    'options': {
                        'a': 'صح',
                        'b': 'خطأ',
                        'c': '',
                        'd': '',
                    },
                    'correct_answer': 'a' if q.get('correct_answer') == True else 'b',
                    'explanation': q.get('explanation', ''),
                }
                legacy_questions.append(legacy_q)
            elif q['question_type'] in ['short_answer', 'long_answer']:
                legacy_q = {
                    'question': q['question_text'],
                    'options': {'a': '', 'b': '', 'c': '', 'd': ''},
                    'correct_answer': q.get('reference_answer', ''),
                    'explanation': q.get('explanation', ''),
                }
                legacy_questions.append(legacy_q)
        
        logger.info(f"✅ Quiz generated with {len(legacy_questions)} questions")
        
        return {
            "success": True,
            "quiz": {
                "title": quiz_dict['title'],
                "description": quiz_dict['description'],
                "questions": legacy_questions
            },
            "num_questions": len(legacy_questions),
            "file_id": file_id,
        }
        
    except ValueError as e:
        logger.error(f"❌ Invalid parameter: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Quiz generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Quiz generation failed: {str(e)}")


@router.post("/generate-advanced", response_model=dict)
async def generate_quiz_advanced(
    config: QuizGenerationConfig,
    user_id: int = Query(..., description="User ID creating the quiz"),
    db: Session = Depends(get_db),
    return_student_view: bool = Query(False, description="Return quiz without answers")
):
    """
    Generate a new quiz based on configuration (advanced endpoint with JSON body)
    """
    try:
        logger.info(f"Quiz generation request: {config.topic}")
        
        quiz = await quiz_service.generate_quiz(config, user_id, db)
        
        quiz_dict = quiz.model_dump()
        
        logger.info(f"Generated quiz with {len(quiz_dict.get('questions', []))} questions")
        
        if return_student_view:
            student_quiz = quiz.student_view()
            logger.info(f"Returning student view with {len(student_quiz.get('questions', []))} questions")
            return {
                "success": True,
                "quiz": student_quiz,
                "message": f"Quiz generated with {len(student_quiz.get('questions', []))} questions"
            }
        
        return {
            "success": True,
            "quiz": quiz_dict,
            "message": f"Quiz generated with {len(quiz_dict.get('questions', []))} questions"
        }
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Quiz generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Quiz generation failed: {str(e)}")


@router.get("/config/options")
async def get_quiz_options():
    """
    Get available quiz configuration options
    """
    return {
        "difficulties": [d.value for d in QuizDifficulty],
        "quiz_types": [t.value for t in QuizType],
        "question_types": [q.value for q in QuestionType],
        "languages": ["ar", "en"],
        "limits": {
            "min_questions": 5,
            "max_questions": 50,
            "min_time_minutes": 5,
            "max_time_minutes": 180
        },
        "defaults": {
            "difficulty": "medium",
            "quiz_type": "mixed",
            "num_questions": 10,
            "language": "ar",
            "include_explanations": True,
            "shuffle_questions": True
        }
    }


@router.post("/evaluate-answer")
async def evaluate_single_answer(
    request: SingleAnswerEvaluation,
    db: Session = Depends(get_db)
):
    """
    Evaluate a single answer
    """
    try:
        logger.info(f"Single answer evaluation: question={request.question_id}")
        
        raise HTTPException(status_code=501, detail="Not implemented yet")
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Answer evaluation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ==================== USER-SPECIFIC ROUTES ====================

@router.get("/user/{user_id}/quizzes")
async def get_user_quizzes(
    user_id: int,
    course_id: Optional[int] = None,
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """
    Get all quizzes for a user
    """
    try:
        from database.quiz_models import QuizDB
        
        query = db.query(QuizDB).filter(QuizDB.user_id == user_id)
        
        if course_id:
            query = query.filter(QuizDB.course_id == course_id)
        
        quizzes = query.order_by(QuizDB.created_at.desc()).limit(limit).all()
        
        return {
            "success": True,
            "quizzes": [
                {
                    "id": q.id,
                    "title": q.title,
                    "difficulty": q.difficulty.value,
                    "quiz_type": q.quiz_type.value,
                    "total_points": q.total_points,
                    "num_questions": len(q.questions),
                    "estimated_time_minutes": q.estimated_time_minutes,
                    "created_at": q.created_at.isoformat()
                }
                for q in quizzes
            ],
            "total": len(quizzes)
        }
        
    except Exception as e:
        logger.error(f"Failed to get user quizzes: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/user/{user_id}/history")
async def get_user_quiz_history(
    user_id: int,
    course_id: Optional[int] = None,
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """
    Get quiz history for a user
    """
    try:
        from database.quiz_models import QuizAttemptDB, QuizDB
        
        query = db.query(QuizAttemptDB).filter(QuizAttemptDB.user_id == user_id)
        
        if course_id:
            query = query.join(QuizDB).filter(QuizDB.course_id == course_id)
        
        attempts = query.order_by(QuizAttemptDB.submitted_at.desc()).limit(limit).all()
        
        return {
            "success": True,
            "user_id": user_id,
            "attempts": [
                {
                    "attempt_id": a.id,
                    "quiz_id": a.quiz_id,
                    "quiz_title": a.quiz.title,
                    "percentage": a.percentage,
                    "grade": a.grade,
                    "passed": a.passed,
                    "submitted_at": a.submitted_at.isoformat()
                }
                for a in attempts
            ],
            "total": len(attempts)
        }
    
    except Exception as e:
        logger.error(f"Failed to get quiz history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== GENERIC PATH PARAMETER ROUTES LAST ====================

@router.get("/{quiz_id}")
async def get_quiz(
    quiz_id: int,
    student_view: bool = Query(True, description="Hide answers for student"),
    db: Session = Depends(get_db)
):
    """
    Get quiz by ID
    """
    try:
        from database.quiz_models import QuizDB
        
        quiz = db.query(QuizDB).filter(QuizDB.id == quiz_id).first()
        
        if not quiz:
            raise HTTPException(status_code=404, detail="Quiz not found")
        
        quiz_data = {
            "id": quiz.id,
            "title": quiz.title,
            "description": quiz.description,
            "difficulty": quiz.difficulty.value,
            "quiz_type": quiz.quiz_type.value,
            "total_points": quiz.total_points,
            "estimated_time_minutes": quiz.estimated_time_minutes,
            "time_limit_minutes": quiz.time_limit_minutes,
            "created_at": quiz.created_at.isoformat(),
            "questions": [
                {
                    "id": q.question_number,
                    "question_type": q.question_type,
                    "question_text": q.question_text,
                    "options": q.options,
                    "correct_answer": None if student_view else q.correct_answer,
                    "correct_answers": None if student_view else q.correct_answers,
                    "explanation": None if student_view else q.explanation,
                    "hint": q.hint,
                    "points": q.points,
                    "difficulty": q.difficulty,
                    "bloom_level": q.bloom_level,
                    "estimated_time_seconds": q.estimated_time_seconds
                }
                for q in sorted(quiz.questions, key=lambda x: x.question_number)
            ]
        }
        
        return {"success": True, "quiz": quiz_data}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get quiz: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{quiz_id}/submit", response_model=dict)
async def submit_quiz(
    quiz_id: int,
    submission: QuizSubmission,
    db: Session = Depends(get_db)
):
    """
    Submit quiz answers for grading
    """
    try:
        logger.info(f"Quiz submission: quiz={quiz_id}, user={submission.user_id}")
        
        from database.quiz_models import QuizDB
        
        quiz_db = db.query(QuizDB).filter(QuizDB.id == quiz_id).first()
        
        if not quiz_db:
            raise HTTPException(status_code=404, detail="Quiz not found")
        
        from services.quiz.quiz_models import GeneratedQuiz, MCQQuestion, TrueFalseQuestion
        
        questions = []
        for q_db in quiz_db.questions:
            question_type = QuestionType(q_db.question_type)
            
            if question_type == QuestionType.MCQ:
                from services.quiz.quiz_models import MCQOption
                options = [MCQOption(**opt) for opt in q_db.options] if q_db.options else []
                
                question = MCQQuestion(
                    id=q_db.question_number,
                    question_text=q_db.question_text,
                    options=options,
                    correct_answer=q_db.correct_answer,
                    explanation=q_db.explanation,
                    hint=q_db.hint,
                    difficulty=QuizDifficulty(q_db.difficulty),
                    points=q_db.points,
                    estimated_time_seconds=q_db.estimated_time_seconds,
                    bloom_level=q_db.bloom_level,
                    source_chunk_ids=q_db.source_chunk_ids or []
                )
            elif question_type == QuestionType.TRUE_FALSE:
                question = TrueFalseQuestion(
                    id=q_db.question_number,
                    question_text=q_db.question_text,
                    correct_answer=q_db.correct_answer == 'true',
                    explanation=q_db.explanation,
                    hint=q_db.hint,
                    difficulty=QuizDifficulty(q_db.difficulty),
                    points=q_db.points,
                    estimated_time_seconds=q_db.estimated_time_seconds,
                    bloom_level=q_db.bloom_level,
                    source_chunk_ids=q_db.source_chunk_ids or []
                )
            else:
                continue
            
            questions.append(question)
        
        config = QuizGenerationConfig(**quiz_db.config)
        
        quiz = GeneratedQuiz(
            id=quiz_db.id,
            title=quiz_db.title,
            description=quiz_db.description,
            config=config,
            questions=questions,
            total_points=quiz_db.total_points,
            estimated_time_minutes=quiz_db.estimated_time_minutes,
            created_at=quiz_db.created_at
        )
        
        result = await quiz_service.evaluate_submission(submission, quiz, db)
        
        return {
            "success": True,
            "result": result.model_dump(),
            "message": f"Quiz evaluated: {result.percentage}% ({result.grade})"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Quiz submission failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{quiz_id}/results/{attempt_id}")
async def get_quiz_results(
    quiz_id: int,
    attempt_id: int,
    db: Session = Depends(get_db)
):
    """
    Get detailed results for a quiz attempt
    """
    try:
        from database.quiz_models import QuizAttemptDB
        
        attempt = db.query(QuizAttemptDB).filter(
            QuizAttemptDB.id == attempt_id,
            QuizAttemptDB.quiz_id == quiz_id
        ).first()
        
        if not attempt:
            raise HTTPException(status_code=404, detail="Quiz attempt not found")
        
        result = {
            "attempt_id": attempt.id,
            "quiz_id": attempt.quiz_id,
            "user_id": attempt.user_id,
            "total_score": attempt.total_score,
            "max_score": attempt.max_score,
            "percentage": attempt.percentage,
            "grade": attempt.grade,
            "passed": attempt.passed,
            "time_spent_seconds": attempt.time_spent_seconds,
            "by_question_type": attempt.by_question_type,
            "by_difficulty": attempt.by_difficulty,
            "by_bloom_level": attempt.by_bloom_level,
            "strengths": attempt.strengths,
            "areas_for_improvement": attempt.areas_for_improvement,
            "recommended_topics": attempt.recommended_topics,
            "submitted_at": attempt.submitted_at.isoformat(),
            "evaluated_at": attempt.evaluated_at.isoformat() if attempt.evaluated_at else None,
            "responses": [
                {
                    "question_id": r.question_id,
                    "student_answer": r.student_answer,
                    "is_correct": r.is_correct,
                    "points_earned": r.points_earned,
                    "points_possible": r.points_possible,
                    "feedback": r.feedback,
                    "explanation": r.explanation
                }
                for r in attempt.responses
            ]
        }
        
        return {"success": True, "result": result}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get quiz results: {e}")
        raise HTTPException(status_code=500, detail=str(e))
