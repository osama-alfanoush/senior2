"""
Quiz Routes - API Gateway
Proxies quiz generation and evaluation requests to RAG Query Service (8005)
"""
from fastapi import APIRouter, HTTPException, Query, Request
from typing import Optional
import logging

from config import settings
from services.service_client import service_client

logger = logging.getLogger(__name__)
router = APIRouter()


# ============================================================================
# QUIZ GENERATION & EVALUATION (RAG Query Service - Port 8005)
# ============================================================================

# ==================== SPECIFIC ROUTES FIRST ====================

@router.post("/generate")
async def generate_quiz(
    request: Request,
    course_id: int = Query(..., description="Course ID"),
    question: str = Query(..., description="Quiz topic or question"),
    num_questions: int = Query(10, description="Number of questions to generate"),
    top_k: int = Query(5, description="Number of contexts to retrieve"),
    quiz_type: str = Query("mixed", description="Quiz type (mixed, mcq, true_false, etc.)"),
    user_id: int = Query(..., description="User ID creating the quiz"),
    file_id: Optional[int] = Query(None, description="Specific file ID to generate from"),
    difficulty: str = Query("medium", description="Difficulty level (easy, medium, hard)"),
    language: str = Query("ar", description="Language (ar or en)"),
    return_student_view: bool = Query(False, description="Return quiz without answers")
):
    """
    🎓 Generate a new quiz based on query parameters (legacy endpoint)
    
    **Features:**
    - Multiple difficulty levels (easy, medium, hard, adaptive)
    - Various question types (MCQ, True/False, Short Answer, etc.)
    - Bloom's Taxonomy alignment
    - Arabic and English support
    
    **Query Parameters:**
    - `course_id`: Course ID (required)
    - `question`: Quiz topic/question (required)
    - `num_questions`: Number of questions (default: 10)
    - `quiz_type`: mixed, mcq, true_false, short_answer (default: mixed)
    - `user_id`: User ID (required)
    - `file_id`: Optional specific file to generate from
    - `difficulty`: easy, medium, hard (default: medium)
    - `language`: ar or en (default: ar)
    - `return_student_view`: Hide answers (default: false)
    """
    try:
        logger.info(f"\n{'='*80}")
        logger.info(f"🎯 API GATEWAY: Quiz generation request")
        logger.info(f"{'='*80}")
        logger.info(f"   Course: {course_id}, User: {user_id}, File: {file_id}")
        logger.info(f"   Question/Topic: {question}")
        logger.info(f"   Num Questions: {num_questions}, Type: {quiz_type}")
        logger.info(f"   Difficulty: {difficulty}, Language: {language}")
        logger.info(f"{'='*80}\n")
        
        # Build query parameters
        params = {
            "course_id": course_id,
            "question": question,
            "num_questions": num_questions,
            "top_k": top_k,
            "quiz_type": quiz_type,
            "user_id": user_id,
            "difficulty": difficulty,
            "language": language,
        }
        
        if file_id:
            params["file_id"] = file_id
        
        if return_student_view:
            params["return_student_view"] = return_student_view
        
        # Proxy to RAG Query Service
        logger.info(f"📡 Proxying to RAG Query Service: {settings.RAG_QUERY_URL}/api/v1/quiz/generate")
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/quiz/generate",
            method="POST",
            params=params  # ✅ Use params, not json_data
        )
        
        if status_code >= 400:
            logger.error(f"❌ RAG service returned error: {status_code}")
            logger.error(f"   Response: {response_data}")
            raise HTTPException(status_code=status_code, detail=response_data)
        
        logger.info(f"✅ Quiz generated successfully via API Gateway")
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Quiz generation failed in API Gateway: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Quiz generation failed: {str(e)}")


@router.post("/generate-advanced")
async def generate_quiz_advanced(
    request: Request,
    return_student_view: bool = Query(False, description="Return quiz without answers")
):
    """
    🎓 Generate a new quiz based on configuration (advanced endpoint with JSON body)
    
    **Request Body:**
    ```json
    {
      "topic": "الرؤية الحاسوبية",
      "course_id": 1,
      "difficulty": "medium",
      "quiz_type": "mixed",
      "num_questions": 10,
      "language": "ar"
    }
    ```
    
    **Query Parameters:**
    - `return_student_view`: If true, returns quiz without correct answers (default: false)
    """
    try:
        body = await request.json()
        logger.info(f"📝 Advanced quiz generation request: topic={body.get('topic', '')[:50]}, course={body.get('course_id')}")
        
        params = {}
        if return_student_view:
            params["return_student_view"] = return_student_view
        
        # Proxy to RAG Query Service
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/quiz/generate-advanced",
            method="POST",
            json_data=body,
            params=params
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        logger.info(f"✅ Quiz generated successfully")
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Quiz generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Quiz generation failed: {str(e)}")


@router.get("/config/options")
async def get_quiz_options():
    """
    ⚙️ Get available quiz configuration options
    
    Returns all available difficulty levels, quiz types, question types, and default settings.
    """
    try:
        logger.info("⚙️ Getting quiz configuration options")
        
        # Proxy to RAG Query Service
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/quiz/config/options",
            method="GET"
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Get quiz options failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get quiz options: {str(e)}")


@router.post("/evaluate-answer")
async def evaluate_single_answer(request: Request):
    """
    📝 Evaluate a single answer (useful for immediate feedback)
    
    **Use case:** Provide instant feedback as student answers each question
    
    **Request Body:**
    ```json
    {
      "question_id": 1,
      "student_answer": "الإجابة",
      "include_feedback": true
    }
    ```
    """
    try:
        body = await request.json()
        logger.info(f"📝 Single answer evaluation: question={body.get('question_id')}")
        
        # Proxy to RAG Query Service
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/quiz/evaluate-answer",
            method="POST",
            json_data=body
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Answer evaluation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Answer evaluation failed: {str(e)}")


# ==================== USER-SPECIFIC ROUTES ====================

@router.get("/user/{user_id}/history")
async def get_user_quiz_history(
    user_id: int,
    course_id: Optional[int] = Query(None, description="Filter by course ID"),
    limit: int = Query(20, ge=1, le=100)
):
    """
    📚 Get quiz history for a user
    
    **Path Parameters:**
    - `user_id`: User ID
    
    **Query Parameters:**
    - `course_id`: Filter by course ID (optional)
    - `limit`: Maximum number of attempts to return (default: 20, max: 100)
    """
    try:
        logger.info(f"📚 Getting quiz history: user={user_id}, course={course_id}, limit={limit}")
        
        params = {"limit": limit}
        if course_id:
            params["course_id"] = course_id
        
        # Proxy to RAG Query Service
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint=f"/api/v1/quiz/user/{user_id}/history",
            method="GET",
            params=params
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Get quiz history failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get quiz history: {str(e)}")


# ==================== GENERIC PATH PARAMETER ROUTES LAST ====================

@router.get("/{quiz_id}")
async def get_quiz(
    quiz_id: int,
    student_view: bool = Query(True, description="Hide answers for student")
):
    """
    📚 Get quiz by ID
    
    **Path Parameters:**
    - `quiz_id`: Quiz ID
    
    **Query Parameters:**
    - `student_view`: If true (default), hides correct answers
    
    Use `student_view=true` (default) to hide correct answers.
    """
    try:
        logger.info(f"📚 Getting quiz: id={quiz_id}, student_view={student_view}")
        
        params = {"student_view": student_view}
        
        # Proxy to RAG Query Service
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint=f"/api/v1/quiz/{quiz_id}",
            method="GET",
            params=params
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Get quiz failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get quiz: {str(e)}")


@router.post("/{quiz_id}/submit")
async def submit_quiz(quiz_id: int, request: Request):
    """
    📝 Submit quiz answers for grading
    
    **Path Parameters:**
    - `quiz_id`: Quiz ID
    
    **Request Body:**
    ```json
    {
      "quiz_id": 123,
      "user_id": 42,
      "answers": {
        "1": "a",
        "2": true,
        "3": "الإجابة النصية"
      },
      "time_spent_seconds": 1200
    }
    ```
    
    **Returns:**
    - Total score and percentage
    - Per-question results with feedback
    - Breakdown by question type and difficulty
    - Strengths and areas for improvement
    """
    try:
        body = await request.json()
        logger.info(f"📝 Quiz submission: quiz={quiz_id}, user={body.get('user_id')}")
        
        # Ensure quiz_id matches path parameter
        body["quiz_id"] = quiz_id
        
        # Proxy to RAG Query Service
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint=f"/api/v1/quiz/{quiz_id}/submit",
            method="POST",
            json_data=body
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        logger.info(f"✅ Quiz submission evaluated successfully")
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Quiz submission failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Quiz submission failed: {str(e)}")


@router.get("/{quiz_id}/results/{attempt_id}")
async def get_quiz_results(quiz_id: int, attempt_id: int):
    """
    📊 Get detailed results for a quiz attempt
    
    **Path Parameters:**
    - `quiz_id`: Quiz ID
    - `attempt_id`: Attempt ID
    """
    try:
        logger.info(f"📊 Getting quiz results: quiz={quiz_id}, attempt={attempt_id}")
        
        # Proxy to RAG Query Service
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint=f"/api/v1/quiz/{quiz_id}/results/{attempt_id}",
            method="GET"
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Get quiz results failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get quiz results: {str(e)}")
