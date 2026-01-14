"""
RAG Service Routes - API Gateway
Proxies requests to RAG Ingest (8006) and RAG Query (8005) services
"""
from fastapi import APIRouter, HTTPException, Query, Request
from typing import Optional, Union
import logging

from config import settings
from services.service_client import service_client

logger = logging.getLogger(__name__)
router = APIRouter()


def parse_optional_bool_param(value: Union[str, bool, None]) -> Optional[bool]:
    """
    Parse optional boolean query parameter.
    Handles empty strings, None, and various boolean representations.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        # Handle empty string as None
        if value == "" or value.strip() == "":
            return None
        # Handle string boolean values
        return value.lower() in ('true', '1', 'yes', 'on', 't')
    return bool(value)


# ============================================================================
# RAG INGEST SERVICE (Port 8006)
# ============================================================================

@router.post("/ingest/process")
async def trigger_ingest(
    course_id: Optional[int] = Query(None, description="Course ID to ingest"),
    chunk_type: str = Query("all", regex="^(all|pdf|transcription|images)$", description="Type of chunks to process: 'all', 'pdf', 'transcription', or 'images'")
):
    """
    🚀 Trigger RAG Ingest Process
    
    Processes pending chunks (PDF, transcription, or images) and generates embeddings.
    Runs as background task in the ingest service.
    
    **Query Parameters:**
    - `course_id`: Filter by specific course (optional)
    - `chunk_type`: 
      - `all`: Process all types (text + images)
      - `pdf`: PDF text chunks only
      - `transcription`: Audio transcription chunks only
      - `images`: Image embeddings only (full pages + extracted figures)
    
    **Example:**
    ```
    # Ingest all pending chunks for course 1
    curl -X POST "http://localhost:2000/rag/ingest/process?course_id=1&chunk_type=all"
    
    # Process images only
    curl -X POST "http://localhost:2000/rag/ingest/process?course_id=1&chunk_type=images"
    ```
    """
    try:
        logger.info(f"🔄 Proxying ingest request: course_id={course_id}, type={chunk_type}")
        
        # Proxy to RAG Ingest Service
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_INGEST_URL,
            endpoint="/api/v1/ingest/process",
            method="POST",
            params={
                "course_id": course_id,
                "chunk_type": chunk_type
            }
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        logger.info(f"✅ Ingest triggered successfully")
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Ingest request failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingest service error: {str(e)}")


@router.get("/ingest/status")
async def get_ingest_status(
    course_id: Optional[int] = Query(None, description="Course ID to check")
):
    """
    📊 Get Ingest Status
    
    Check how many chunks/images are pending embedding for a course.
    
    **Returns:**
    - `pdf_pending`: Number of PDF chunks waiting
    - `trans_pending`: Number of transcription chunks waiting
    - `images_pending`: Number of images waiting (full pages + extracted figures)
    - `full_pages_pending`: Full page screenshots pending
    - `extracted_figures_pending`: Extracted figures pending
    
    **Example:**
    ```
    curl "http://localhost:2000/rag/ingest/status?course_id=1"
    ```
    """
    try:
        logger.info(f"📊 Checking ingest status for course_id={course_id}")
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_INGEST_URL,
            endpoint="/api/v1/ingest/status",
            method="GET",
            params={"course_id": course_id} if course_id else {}
        )
        
        if status_code >= 400:
            logger.error(f"❌ Ingest status check failed: {response_data}")
            raise HTTPException(status_code=status_code, detail=response_data)
        
        logger.info(f"✅ Ingest status retrieved: {response_data}")
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Status check failed: {e}", exc_info=True)
        # Return safe defaults instead of raising error
        return {
            "course_id": course_id,
            "pdf_pending": 0,
            "trans_pending": 0,
            "images_pending": 0,
            "full_pages_pending": 0,
            "extracted_figures_pending": 0,
            "error": str(e)
        }


@router.post("/ingest/process/images")
async def trigger_image_ingest(
    course_id: Optional[int] = Query(None, description="Course ID to ingest"),
    image_type: str = Query("all", regex="^(all|full_pages|extracted_figures)$", description="Type of images to process")
):
    """
    🖼️ Trigger Image Embedding Process
    
    Generate embeddings for images (full page screenshots or extracted figures).
    
    **Query Parameters:**
    - `course_id`: Filter by specific course (optional)
    - `image_type`: 
      - `all`: Process both full pages and extracted figures
      - `full_pages`: Full page screenshots only (ColPali embeddings)
      - `extracted_figures`: Extracted figures only (SigLIP embeddings)
    
    **Example:**
    ```
    # Process all images for course 1
    curl -X POST "http://localhost:2000/rag/ingest/process/images?course_id=1&image_type=all"
    ```
    """
    try:
        logger.info(f"🖼️ Proxying image ingest request: course_id={course_id}, type={image_type}")
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_INGEST_URL,
            endpoint="/api/v1/ingest/process/images",
            method="POST",
            params={
                "course_id": course_id,
                "image_type": image_type
            }
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        logger.info(f"✅ Image ingest triggered successfully")
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Image ingest request failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Image ingest service error: {str(e)}")


# ============================================================================
# RAG QUERY SERVICE (Port 8005)
# ============================================================================

@router.get("/query")
async def query_rag_get_info():
    """
    GET handler for /rag/query endpoint info
    Returns information about the RAG query endpoint
    """
    return {
        "message": "This endpoint is for RAG queries",
        "method": "POST",
        "endpoint": "/rag/query",
        "description": "Query the RAG system to answer student questions",
        "required_parameters": {
            "question": "Request body (string) - The question to answer",
            "course_id": "Request body (integer) - The course ID",
            "top_k": "Request body (integer, optional) - Number of results to retrieve"
        },
        "optional_query_parameters": {
            "use_hybrid": "Enable hybrid search (default: true)",
            "merge_chunks": "Merge small chunks (default: true)",
            "rewrite_strategy": "Query rewriting strategy: 'hyde', 'step_back', 'multi_query', 'decompose' (optional)",
            "use_query_expansion": "Enable query expansion (optional)",
            "use_cove": "Enable Chain of Verification (default: true)",
            "use_self_reflection": "Enable Self-RAG (default: true)",
            "use_unified_search": "Enable unified multi-modal search (default: true)",
            "include_images": "Include images in search (optional)",
            "use_cache": "Enable caching (default: true)"
        },
        "example_request": {
            "method": "POST",
            "url": "/rag/query?use_hybrid=true&rewrite_strategy=hyde",
            "body": {
                "question": "ما هي الرؤية الحاسوبية؟",
                "course_id": 1,
                "top_k": 5
            }
        },
        "available_endpoints": {
            "POST /rag/query": "Main query endpoint",
            "POST /rag/query/advanced": "Experimental query mode (tests all strategies)",
            "GET /rag/query/strategies": "List available query strategies",
            "GET /rag/query/health": "Health check",
            "GET /rag/query/metrics": "Performance metrics",
            "GET /rag/query/cache/stats": "Cache statistics"
        }
    }

@router.post("/query")
async def query_rag(
    request: Request,
    use_hybrid: bool = Query(True, description="Enable hybrid search"),
    merge_chunks: bool = Query(True, description="Merge small chunks"),
    rewrite_strategy: Optional[str] = Query(None, description="hyde | step_back | multi_query | decompose"),
    use_cove: bool = Query(True, description="Enable Chain of Verification"),
    use_self_reflection: bool = Query(True, description="Enable Self-RAG"),
    use_unified_search: bool = Query(True, description="Enable unified multi-modal search (text + images)"),
    use_cache: bool = Query(True, description="Enable caching")
):
    """
    🤖 Query RAG System - Answer Student Questions
    
    Advanced RAG with 8 optimization techniques:
    - Query Rewriting (HyDE, Step-back, Multi-query, Decompose)
    - Hybrid Search (semantic + keyword)
    - RRF Fusion (multi-query combination)
    - Smart Reranking (multi-signal scoring)
    - Chunk Merging (fix fragmentation)
    - Self-RAG (answer validation)
    - Auto-correction (regenerate if quality low)
    - Caching (30-min TTL)
    
    **Request Body:**
    ```
    {
      "question": "ما هي الرؤية الحاسوبية؟",
      "course_id": 1,
      "top_k": 5
    }
    ```
    
    **Query Strategies:**
    - `hyde`: Best for definitions ("what is")
    - `step_back`: Best for concepts ("how", "why")
    - `multi_query`: Best for comparisons
    - `decompose`: Best for complex multi-part questions
    - `null`: Direct retrieval (fastest)
    
    **Response:**
    ```
    {
      "answer": "الرؤية الحاسوبية هي...",
      "sources": [...],
      "response_time_ms": 15420.5,
      "optimization": {
        "query_rewriting": "hyde",
        "reflection_scores": {
          "relevance": 4,
          "support": 3,
          "usefulness": 4
        }
      },
      "from_cache": false
    }
    ```
    
    **Performance:**
    - Simple query: 12-15s
    - HyDE: 14-18s (+30% accuracy)
    - Step-back: 13-16s (+25% accuracy)
    - Multi-query: 16-20s (+35% recall)
    - Cached: 50ms
    """
    try:
        # Parse JSON body
        body = await request.json()
        
        # Get optional boolean parameters from query string manually to handle empty strings
        query_params = dict(request.query_params)
        use_query_expansion_str = query_params.get("use_query_expansion")
        include_images_str = query_params.get("include_images")
        
        # Convert string query parameters to proper boolean types
        # Handle empty strings as None (auto-detect)
        use_query_expansion_bool = parse_optional_bool_param(use_query_expansion_str)
        include_images_bool = parse_optional_bool_param(include_images_str)
        
        logger.info(
            f"🔍 RAG Query: course={body.get('course_id')}, "
            f"strategy={rewrite_strategy}, q={body.get('question', '')[:50]}..."
        )
        
        # Proxy to RAG Query Service
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/",
            method="POST",
            json_data=body,
            params={
                "use_hybrid": use_hybrid,
                "merge_chunks": merge_chunks,
                "rewrite_strategy": rewrite_strategy,
                "use_query_expansion": use_query_expansion_bool,
                "use_cove": use_cove,
                "use_self_reflection": use_self_reflection,
                "use_unified_search": use_unified_search,
                "include_images": include_images_bool,
                "use_cache": use_cache
            }
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        # Log performance metrics
        response_time = response_data.get("response_time_ms", 0)
        from_cache = response_data.get("from_cache", False)
        
        if from_cache:
            logger.info(f"✅ Cache HIT - {response_time}ms")
        else:
            logger.info(f"✅ Query completed - {response_time}ms")
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ RAG query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"RAG query service error: {str(e)}")


@router.post("/query/advanced")
async def query_rag_advanced(request: Request):
    """
    🔬 Experimental Query Mode
    
    Tests **all 3 strategies** (HyDE, Step-back, Multi-query) and returns
    the best result based on self-reflection scores.
    
    ⚠️ **Warning**: Takes 3x longer (~40-60s)
    
    **Use when:**
    - You want the highest quality answer
    - Response time is not critical
    - Testing which strategy works best
    
    **Request Body:** Same as `/query`
    
    **Response:** Includes `strategies_tested` and best strategy selected
    """
    try:
        body = await request.json()
        
        logger.info(f"🧪 Experimental query for course {body.get('course_id')}")
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/advanced",
            method="POST",
            json_data=body
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        logger.info(f"✅ Experimental query completed")
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Experimental query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"RAG query service error: {str(e)}")


@router.get("/query/strategies")
async def list_strategies():
    """
    📚 List Query Strategies
    
    Get detailed information about all available query rewriting strategies.
    
    **Returns:**
    - Strategy descriptions
    - Best use cases
    - Performance characteristics
    - Accuracy improvements
    - Recommendations
    """
    try:
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/strategies",
            method="GET"
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Strategies request failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"RAG query service error: {str(e)}")


@router.get("/query/health")
async def query_health():
    """
    ❤️ RAG Query Service Health Check
    
    Returns service status, model information, and enabled features.
    """
    try:
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/health",
            method="GET"
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Health check failed: {e}", exc_info=True)
        raise HTTPException(status_code=503, detail=f"RAG query service unavailable: {str(e)}")


@router.get("/query/metrics")
async def query_metrics():
    """
    📊 RAG Query Metrics
    
    Get performance metrics and statistics.
    """
    try:
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/metrics",
            method="GET"
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Metrics request failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"RAG query service error: {str(e)}")


@router.get("/query/cache/stats")
async def cache_stats():
    """
    📈 Cache Statistics
    
    Get query cache statistics (size, TTL, hit rate).
    """
    try:
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/cache/stats",
            method="GET"
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Cache stats failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"RAG query service error: {str(e)}")


@router.post("/query/cache/clear")
async def clear_cache():
    """
    🗑️ Clear Query Cache
    
    Clear all cached query results.
    """
    try:
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/cache/clear",
            method="POST"
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        logger.info("🗑️ Query cache cleared")
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Cache clear failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"RAG query service error: {str(e)}")


# ============================================================================
# CONVERSATION MANAGEMENT (NEW)
# ============================================================================

@router.post("/query/conversations")
async def create_conversation(request: Request):
    """
    📝 Create a new conversation
    
    Create a new conversation for storing chat history.
    
    **Request Body:**
    ```
    {
      "user_id": 1,
      "course_id": 1,
      "title": "Optional title"
    }
    ```
    """
    try:
        body = await request.json()
        logger.info(f"📝 Creating conversation for user {body.get('user_id')}, course {body.get('course_id')}")
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/conversations",
            method="POST",
            json_data=body
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Create conversation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to create conversation: {str(e)}")


@router.get("/query/conversations/{user_id}")
async def get_user_conversations(
    user_id: int,
    course_id: Optional[int] = Query(None, description="Filter by course ID"),
    limit: int = Query(20, ge=1, le=100)
):
    """
    📚 Get all conversations for a user
    
    Returns list of conversations ordered by most recent activity.
    
    **Path Parameters:**
    - `user_id`: User ID
    
    **Query Parameters:**
    - `course_id`: Filter by specific course (optional)
    - `limit`: Maximum number of conversations to return (default: 20)
    """
    try:
        logger.info(f"📚 Getting conversations for user {user_id}, course {course_id}")
        
        params = {"limit": limit}
        if course_id:
            params["course_id"] = course_id
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint=f"/api/v1/query/conversations/{user_id}",
            method="GET",
            params=params
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Get conversations failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get conversations: {str(e)}")


@router.post("/query/conversations/{conversation_id}/messages")
async def add_message_to_conversation(conversation_id: int, request: Request):
    """
    💬 Add a message to a conversation
    
    Used to save YouTube video messages, quiz messages, etc. to conversations.
    """
    try:
        body = await request.json()
        logger.info(f"💬 Adding message to conversation {conversation_id}")
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint=f"/api/v1/query/conversations/{conversation_id}/messages",
            method="POST",
            json_data=body
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Add message failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to add message: {str(e)}")


@router.get("/query/conversations/{user_id}/{conversation_id}")
async def get_conversation_detail(user_id: int, conversation_id: int):
    """
    💬 Get full conversation with all messages
    
    Returns conversation details and complete message history.
    
    **Path Parameters:**
    - `user_id`: User ID
    - `conversation_id`: Conversation ID
    """
    try:
        logger.info(f"💬 Getting conversation {conversation_id} for user {user_id}")
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint=f"/api/v1/query/conversations/{user_id}/{conversation_id}",
            method="GET"
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Get conversation detail failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get conversation: {str(e)}")


@router.delete("/query/conversations/{user_id}/{conversation_id}")
async def delete_conversation(user_id: int, conversation_id: int):
    """
    🗑️ Delete a conversation
    
    Marks conversation as inactive. Messages are preserved for analytics.
    
    **Path Parameters:**
    - `user_id`: User ID
    - `conversation_id`: Conversation ID
    """
    try:
        logger.info(f"🗑️ Deleting conversation {conversation_id} for user {user_id}")
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint=f"/api/v1/query/conversations/{user_id}/{conversation_id}",
            method="DELETE"
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Delete conversation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to delete conversation: {str(e)}")


@router.post("/query/feedback")
async def submit_feedback(request: Request):
    """
    ⭐ Submit feedback on a response
    
    Help improve the system by providing feedback on answer quality.
    
    **Request Body:**
    ```
    {
      "message_id": 1,
      "user_id": 1,
      "rating": 5,
      "is_helpful": true,
      "feedback_text": "Great answer!"
    }
    ```
    """
    try:
        body = await request.json()
        logger.info(f"⭐ Feedback for message {body.get('message_id')} from user {body.get('user_id')}")
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/feedback",
            method="POST",
            json_data=body
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Submit feedback failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to submit feedback: {str(e)}")


@router.post("/query/youtube")
async def search_youtube_video(
    request: Request,
    max_results: int = Query(5, ge=1, le=10, description="Number of videos to return (1-10)")
):
    """
    🎥 Search for relevant YouTube videos based on the question
    
    Uses Google YouTube API to find educational videos related to the question.
    Returns up to 5 videos by default.
    
    **Request Body:**
    ```
    {
      "question": "ما هي الرؤية الحاسوبية؟",
      "course_id": 1
    }
    ```
    
    **Query Parameters:**
    - `max_results`: Number of videos to return (1-10, default: 5)
    
    **Response:**
    ```
    {
      "success": true,
      "videos": [
        {
          "video_id": "abc123",
          "title": "Video Title",
          "url": "https://www.youtube.com/watch?v=abc123",
          "thumbnail": "...",
          "channel_title": "Channel Name"
        }
      ],
      "count": 5
    }
    ```
    """
    try:
        body = await request.json()
        logger.info(f"🎥 YouTube search for question: {body.get('question', '')[:50]}... (max: {max_results})")
        
        params = {"max_results": max_results}
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/youtube",
            method="POST",
            json_data=body,
            params=params
        )
        
        if status_code >= 400:
            raise HTTPException(status_code=status_code, detail=response_data)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ YouTube search failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"YouTube search failed: {str(e)}")


@router.get("/query/course/{course_id}/files")
async def get_course_files_for_quiz(course_id: int, request: Request):
    """
    📚 Get available PDF files/lectures for a course
    
    Returns list of PDF files that can be used for quiz generation.
    Gets PDFs from the file processor service.
    """
    try:
        logger.info(f"📚 Getting PDF files for course {course_id}")
        
        # Get PDF files from file processor service
        headers = {"Authorization": request.headers.get("Authorization", "")}
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint=f"/pdf/course/{course_id}",
            method="GET",
            headers=headers
        )
        
        if status_code >= 400:
            # If PDF processor fails, try RAG service fallback
            logger.warning(f"⚠️ PDF processor returned {status_code}, trying RAG service fallback")
            try:
                rag_response, rag_status = await service_client.proxy_request(
                    service_url=settings.RAG_QUERY_URL,
                    endpoint=f"/api/v1/query/course/{course_id}/files",
                    method="GET"
                )
                if rag_status == 200:
                    return rag_response
            except:
                pass
            
            raise HTTPException(status_code=status_code, detail=response_data)
        
        # Transform PDF files to our format
        if isinstance(response_data, list):
            files = [
                {
                    "file_id": f.get("id"),
                    "chunk_type": "pdf",
                    "name": f.get("filename", f"PDF {f.get('id')}"),
                    "filename": f.get("filename"),
                    "uploaded_at": f.get("uploaded_at")
                }
                for f in response_data if f.get("id")
            ]
            
            return {
                "success": True,
                "course_id": course_id,
                "files": files
            }
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Failed to get course files: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get course files: {str(e)}")


@router.post("/query/quiz")
async def generate_quiz(
    request: Request,
    num_questions: int = Query(10, ge=10, le=50, description="Number of quiz questions to generate (10-50)"),
    file_id: Optional[int] = Query(None, description="Optional: Generate quiz from specific file/lecture")
):
    """
    📝 Generate a quiz based on the question and course content
    
    Uses RAG to retrieve relevant context, then generates quiz questions with multiple choice answers.
    
    **Request Body:**
    ```
    {
      "question": "ما هي الرؤية الحاسوبية؟",
      "course_id": 1,
      "top_k": 5
    }
    ```
    
    **Query Parameters:**
    - `num_questions`: Number of quiz questions to generate (1-10, default: 5)
    
    **Response:**
    ```
    {
      "success": true,
      "quiz": {
        "title": "عنوان الاختبار",
        "description": "وصف",
        "questions": [
          {
            "question": "نص السؤال",
            "options": {
              "a": "الخيار الأول",
              "b": "الخيار الثاني",
              "c": "الخيار الثالث",
              "d": "الخيار الرابع"
            },
            "correct_answer": "a",
            "explanation": "شرح الإجابة"
          }
        ]
      }
    }
    ```
    """
    try:
        body = await request.json()
        logger.info(f"📝 Quiz generation for course {body.get('course_id')}, file_id={file_id}, num_questions={num_questions}, question: {body.get('question', '')[:50]}...")
        
        params = {"num_questions": num_questions}
        if file_id is not None:
            params["file_id"] = file_id
        
        response_data, status_code = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/quiz",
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


# ============================================================================
# COMBINED HEALTH CHECK
# ============================================================================

@router.get("/health")
async def rag_health():
    """
    ❤️ Complete RAG System Health Check
    
    Checks both RAG Ingest and RAG Query services.
    """
    health_status = {
        "rag_system": "healthy",
        "services": {}
    }
    
    # Check RAG Query Service
    try:
        query_response, query_status = await service_client.proxy_request(
            service_url=settings.RAG_QUERY_URL,
            endpoint="/api/v1/query/health",
            method="GET"
        )
        health_status["services"]["query"] = {
            "status": "healthy" if query_status == 200 else "unhealthy",
            "url": settings.RAG_QUERY_URL,
            "details": query_response if query_status == 200 else None
        }
    except Exception as e:
        health_status["services"]["query"] = {
            "status": "unhealthy",
            "url": settings.RAG_QUERY_URL,
            "error": str(e)
        }
        health_status["rag_system"] = "degraded"
    
    # Check RAG Ingest Service (simple check)
    try:
        ingest_response, ingest_status = await service_client.proxy_request(
            service_url=settings.RAG_INGEST_URL,
            endpoint="/health",
            method="GET"
        )
        health_status["services"]["ingest"] = {
            "status": "healthy" if ingest_status == 200 else "unhealthy",
            "url": settings.RAG_INGEST_URL,
            "details": ingest_response if ingest_status == 200 else None
        }
    except Exception as e:
        health_status["services"]["ingest"] = {
            "status": "unhealthy",
            "url": settings.RAG_INGEST_URL,
            "error": str(e)
        }
        health_status["rag_system"] = "degraded"
    
    # Determine overall status code
    if health_status["rag_system"] == "healthy":
        return health_status
    else:
        raise HTTPException(status_code=503, detail=health_status)
