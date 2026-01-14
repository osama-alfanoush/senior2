from fastapi import APIRouter, HTTPException, Query as QueryParam, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import Optional, List, Union

from schemas.query import (
    QueryRequest, QueryResponse, 
    ConversationCreate, ConversationResponse, ConversationDetailResponse,
    ConversationListResponse, MessageResponse,
    FeedbackRequest, FeedbackResponse
)
from services.rag_service import RAGService
from services.cache_service import CacheService
from services.chat_history_service import ChatHistoryService
from services.youtube_service import YouTubeService
from services.llm_service import LLMService
from services.streaming_service import StreamingRAGService
from database.session import get_db
from database.models import Conversation, ChatMessage
from config import settings
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/query", tags=["Advanced RAG Query with Memory"])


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


# Initialize services
rag_service = RAGService()
streaming_rag_service = StreamingRAGService(rag_service)
cache_service = CacheService(ttl_minutes=30)
chat_history_service = ChatHistoryService(memory_size=5)
youtube_service = YouTubeService()
llm_service = LLMService()


@router.post("/", response_model=QueryResponse)
async def query_rag(
    request: QueryRequest,
    db: Session = Depends(get_db),
    http_request: Request = None,
    use_hybrid: bool = QueryParam(True, description="Enable hybrid search (keyword + semantic)"),
    merge_chunks: bool = QueryParam(True, description="Merge small adjacent chunks for better context"),
    rewrite_strategy: str = QueryParam(None, description="Query rewriting: 'hyde', 'step_back', 'multi_query', 'decompose', or None"),
    use_query_expansion: Union[str, bool, None] = QueryParam(None, description="Enable query expansion (auto-detect if None). Accepts: true, false, 'true', 'false', or empty string"),
    use_cove: bool = QueryParam(True, description="Enable Chain of Verification (reduces hallucinations)"),
    use_self_reflection: bool = QueryParam(True, description="Enable Self-RAG validation and correction"),
    use_unified_search: bool = QueryParam(True, description="Enable unified multi-modal search (text + images)"),
    include_images: Union[str, bool, None] = QueryParam(None, description="Include images in search (None = auto-detect). Accepts: true, false, 'true', 'false', or empty string"),
    use_cache: bool = QueryParam(True, description="Enable query result caching"),
    generate_suggestions: bool = QueryParam(False, description="Generate follow-up question suggestions")
):
    """
    🚀 Advanced RAG Query System with Conversation Memory
    
    ## NEW: Conversation Memory Feature
    - Pass `user_id` to enable chat history storage
    - Pass `conversation_id` to continue an existing conversation
    - The system remembers the last 5 messages for context
    - Responses reference previous messages when relevant
    
    ## Features:
    
    ### Query Rewriting Strategies:
    - **HyDE** (Hypothetical Document Embeddings): Generates hypothetical answer first, then retrieves similar content
    - **Step-back**: Abstracts query to higher-level concepts for better conceptual understanding
    - **Multi-query**: Generates 3 diverse query variations for comprehensive retrieval
    - **Decompose**: Breaks complex questions into simpler sub-questions
    
    ### Retrieval Optimization:
    - **Hybrid Search**: Combines semantic similarity with keyword matching
    - **Chunk Merging**: Fixes fragmented audio transcription chunks
    - **RRF Fusion**: Reciprocal Rank Fusion for multi-query results
    - **Smart Reranking**: Multi-signal scoring with metadata
    
    ### Answer Quality:
    - **Self-RAG**: Validates answer relevance, support, and usefulness
    - **Auto-correction**: Regenerates answer if quality scores are low
    - **Source Citations**: Returns ranked sources with similarity scores
    
    ### Conversation Memory:
    - **Persistent Storage**: All conversations stored in PostgreSQL
    - **Context Awareness**: Last 5 messages included in LLM prompt
    - **Follow-up Support**: "أوضح أكثر" or "ما قلته سابقاً" understood
    - **Session Management**: Create, continue, and manage conversations
    
    ## Example Usage:
    
    ```
    # Start a new conversation with memory
    curl -X POST "/api/v1/query/" \\
      -d '{"question": "ما هي الرؤية الحاسوبية؟", "course_id": 1, "user_id": 42}'
    
    # Continue the conversation
    curl -X POST "/api/v1/query/" \\
      -d '{"question": "أوضح أكثر", "course_id": 1, "user_id": 42, "conversation_id": 1}'
    ```
    """
    try:
        # Convert string query parameters to proper boolean types
        # Handle empty strings as None (auto-detect)
        use_query_expansion_bool = parse_optional_bool_param(use_query_expansion)
        include_images_bool = parse_optional_bool_param(include_images)
        
        logger.info(f"📥 Query received | course={request.course_id} | user={request.user_id} | conv={request.conversation_id} | q={request.question[:50]}...")
        
        # Check cache first (only if no conversation context)
        use_cached = use_cache and not request.user_id  # Don't cache when using memory
        
        if use_cached:
            cached = cache_service.get(
                question=request.question,
                course_id=request.course_id,
                file_id=request.file_id,
                rewrite_strategy=rewrite_strategy,
                use_hybrid=use_hybrid,
                include_images=include_images_bool,
                use_self_reflection=use_self_reflection
            )
            if cached:
                logger.info("✅ Cache HIT - returning cached result")
                cached["from_cache"] = True
                return cached
        
        # Execute advanced RAG pipeline with memory
        result = await rag_service.query(
            question=request.question,
            course_id=request.course_id,
            top_k=request.top_k,
            use_hybrid=use_hybrid,
            merge_chunks=merge_chunks,
            rewrite_strategy=rewrite_strategy,
            use_query_expansion=use_query_expansion_bool,
            use_self_reflection=use_self_reflection,
            # Memory parameters
            db=db if request.user_id else None,
            user_id=request.user_id,
            conversation_id=request.conversation_id,
            use_memory=request.use_memory if request.use_memory is not None else True,
            generate_suggestions=generate_suggestions,
            # Multi-modal search
            use_unified_search=use_unified_search,
            include_images=include_images_bool
        )
        
        result["from_cache"] = False
        
        # Cache result for future queries (only if no user context)
        if use_cached:
            cache_service.set(
                question=request.question,
                course_id=request.course_id,
                result=result,
                file_id=request.file_id,
                rewrite_strategy=rewrite_strategy,
                use_hybrid=use_hybrid,
                include_images=include_images_bool,
                use_self_reflection=use_self_reflection
            )
        
        return result
    
    except Exception as e:
        logger.error(f"❌ Query failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, 
            detail=f"Advanced RAG query failed: {str(e)}"
        )


@router.post("/advanced")
async def query_rag_advanced(
    request: QueryRequest,
    db: Session = Depends(get_db),
    use_cache: bool = QueryParam(False, description="Disable cache for testing")
):
    """
    🔬 Experimental: Try all rewriting strategies and return best result
    
    This endpoint tests HyDE, Step-back, and Multi-query simultaneously,
    then returns the result with highest self-reflection scores.
    
    ⚠️ Warning: Takes 3x longer due to multiple strategies
    """
    try:
        strategies = ["hyde", "step_back", "multi_query"]
        results = []
        
        for strategy in strategies:
            logger.info(f"Testing strategy: {strategy}")
            result = await rag_service.query(
                question=request.question,
                course_id=request.course_id,
                top_k=request.top_k,
                use_hybrid=True,
                merge_chunks=True,
                rewrite_strategy=strategy,
                use_self_reflection=True,
                db=db if request.user_id else None,
                user_id=request.user_id,
                conversation_id=request.conversation_id,
                use_memory=request.use_memory if request.use_memory is not None else True
            )
            results.append(result)
        
        # Pick best result based on self-reflection scores
        best_result = max(
            results, 
            key=lambda r: sum(r["optimization"].get("reflection_scores", {}).values())
        )
        
        best_result["experimental"] = True
        best_result["strategies_tested"] = strategies
        
        return best_result
    
    except Exception as e:
        logger.error(f"❌ Advanced query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Conversation Management Endpoints ====================

@router.post("/conversations", response_model=ConversationResponse)
async def create_conversation(
    request: ConversationCreate,
    db: Session = Depends(get_db)
):
    """
    📝 Create a new conversation session
    
    Use this to explicitly start a new conversation.
    Conversations are also auto-created when querying with user_id.
    """
    try:
        conversation = chat_history_service.create_conversation(
            db=db,
            user_id=request.user_id,
            course_id=request.course_id,
            title=request.title
        )
        
        return ConversationResponse(
            id=conversation.id,
            user_id=conversation.user_id,
            course_id=conversation.course_id,
            title=conversation.title,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            is_active=conversation.is_active,
            message_count=0
        )
    
    except Exception as e:
        logger.error(f"❌ Failed to create conversation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/conversations/{user_id}", response_model=ConversationListResponse)
async def get_user_conversations(
    user_id: int,
    course_id: Optional[int] = QueryParam(None, description="Filter by course ID"),
    limit: int = QueryParam(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """
    📚 Get all conversations for a user
    
    Returns list of conversations ordered by most recent activity.
    Optionally filter by course_id.
    """
    try:
        conversations = chat_history_service.get_user_conversations(
            db=db,
            user_id=user_id,
            course_id=course_id,
            limit=limit
        )
        
        result = []
        for conv in conversations:
            msg_count = db.query(ChatMessage).filter(
                ChatMessage.conversation_id == conv.id
            ).count()
            
            result.append(ConversationResponse(
                id=conv.id,
                user_id=conv.user_id,
                course_id=conv.course_id,
                title=conv.title,
                created_at=conv.created_at,
                updated_at=conv.updated_at,
                is_active=conv.is_active,
                message_count=msg_count
            ))
        
        return ConversationListResponse(
            conversations=result,
            total=len(result)
        )
    
    except Exception as e:
        logger.error(f"❌ Failed to get conversations: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/conversations/{user_id}/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation_detail(
    user_id: int,
    conversation_id: int,
    db: Session = Depends(get_db)
):
    """
    💬 Get full conversation with all messages
    
    Returns conversation details and complete message history.
    """
    try:
        conversation = chat_history_service.get_conversation(db, conversation_id)
        
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        if conversation.user_id != user_id:
            raise HTTPException(status_code=403, detail="Access denied")
        
        messages = chat_history_service.get_conversation_messages(db, conversation_id)
        stats = chat_history_service.get_conversation_stats(db, conversation_id)
        
        # Regenerate presigned URLs for images (they expire after 1 hour)
        # Use the existing rag_service instance from module level
        print(f"\n{'='*80}")
        print(f"📥 Retrieving conversation {conversation_id} with {len(messages)} messages")
        logger.info(f"📥 Retrieving conversation {conversation_id} with {len(messages)} messages")
        
        processed_messages = []
        total_images_found = 0
        for msg in messages:
            # Deep copy message_metadata to avoid modifying the original
            import copy
            metadata = copy.deepcopy(msg.message_metadata) if msg.message_metadata else {}
            
            # Debug: Check what we got from database
            print(f"   🔍 Message {msg.id}: metadata type={type(msg.message_metadata)}, has_images key={'Yes' if (msg.message_metadata and 'has_images' in msg.message_metadata) else 'No'}")
            if msg.message_metadata:
                print(f"      Metadata keys: {list(msg.message_metadata.keys())}")
                if 'images' in msg.message_metadata:
                    print(f"      Images in metadata: {len(msg.message_metadata['images']) if isinstance(msg.message_metadata['images'], list) else 'Not a list'}")
            
            # Check for images in metadata
            if metadata.get("images") and isinstance(metadata["images"], list):
                image_count = len(metadata["images"])
                total_images_found += image_count
                print(f"   📸 Message {msg.id} has {image_count} images in metadata")
                logger.info(f"   📸 Message {msg.id} has {image_count} images in metadata")
                
                regenerated_count = 0
                for img in metadata["images"]:
                    minio_path = img.get("minio_path")
                    if minio_path:
                        try:
                            # Regenerate presigned URL
                            new_url = rag_service._get_presigned_url(minio_path, expires_seconds=3600)
                            if new_url:
                                img["image_url"] = new_url
                                regenerated_count += 1
                        except Exception as e:
                            logger.warning(f"   ⚠️ Failed to regenerate URL for image {img.get('chunk_id')}: {e}")
                    else:
                        logger.warning(f"   ⚠️ Image {img.get('chunk_id')} has no minio_path")
                
                if regenerated_count > 0:
                    print(f"   🔄 Regenerated {regenerated_count}/{image_count} image URLs for message {msg.id}")
                    logger.info(f"   🔄 Regenerated {regenerated_count}/{image_count} image URLs for message {msg.id}")
                else:
                    print(f"   ⚠️ No URLs regenerated for message {msg.id} (may already be valid)")
                    logger.warning(f"   ⚠️ No URLs regenerated for message {msg.id} (may already be valid)")
            else:
                # Check if message_metadata exists but has no images
                if metadata and "has_images" in metadata and metadata.get("has_images"):
                    print(f"   ⚠️ Message {msg.id} has has_images=True but no images array")
                    logger.warning(f"   ⚠️ Message {msg.id} has has_images=True but no images array")
            
            # Debug: Log metadata before creating MessageResponse
            if metadata.get("images"):
                print(f"   ✅ Message {msg.id}: Including {len(metadata['images'])} images in response")
                logger.info(f"   ✅ Message {msg.id}: Including {len(metadata['images'])} images in response")
                if len(metadata['images']) > 0:
                    first_img = metadata['images'][0]
                    print(f"      First image: chunk_id={first_img.get('chunk_id')}, has_url={'Yes' if first_img.get('image_url') else 'No'}, has_minio_path={'Yes' if first_img.get('minio_path') else 'No'}")
                    logger.info(f"      First image: chunk_id={first_img.get('chunk_id')}, has_url={'Yes' if first_img.get('image_url') else 'No'}, has_minio_path={'Yes' if first_img.get('minio_path') else 'No'}")
            
            # Extract images from metadata for top-level access
            images_list = metadata.get("images", []) if metadata else []
            has_images_flag = metadata.get("has_images", False) if metadata else False
            image_count_num = metadata.get("image_count", 0) if metadata else 0
            
            # Ensure images_list is always a list (not None)
            if images_list is None:
                images_list = []
            
            # Debug: Print what we're about to set
            if len(images_list) > 0:
                print(f"   🔍 Setting images for message {msg.id}: {len(images_list)} images")
                print(f"      has_images={has_images_flag}, image_count={image_count_num}")
            
            msg_response = MessageResponse(
                id=msg.id,
                conversation_id=msg.conversation_id,
                role=msg.role,
                content=msg.content,
                created_at=msg.created_at,
                sources=msg.sources,
                model=msg.model,
                response_time_ms=msg.response_time_ms,
                total_tokens=msg.total_tokens,
                message_metadata=metadata,
                # Set top-level image fields for easy frontend access
                images=images_list,
                has_images=has_images_flag,
                image_count=image_count_num
            )
            
            # Verify the fields were set correctly
            if len(images_list) > 0:
                print(f"   ✅ MessageResponse created: images={len(msg_response.images)}, has_images={msg_response.has_images}")
            
            processed_messages.append(msg_response)
        
        print(f"📤 Returning conversation with {len(processed_messages)} messages, {total_images_found} total images")
        logger.info(f"📤 Returning conversation with {len(processed_messages)} messages, {total_images_found} total images")
        
        # Final verification: Check if images are in the response
        for proc_msg in processed_messages:
            if proc_msg.images and len(proc_msg.images) > 0:
                print(f"   ✅ Final check: Message {proc_msg.id} has {len(proc_msg.images)} images in response (top-level field)")
                print(f"      First image URL: {proc_msg.images[0].get('image_url', 'No URL')[:50]}...")
                # Debug: Print the actual model dict to see what will be serialized
                try:
                    msg_dict = proc_msg.model_dump()
                    print(f"      🔍 Serialized model has 'images' key: {'Yes' if 'images' in msg_dict else 'No'}")
                    print(f"      🔍 Serialized 'images' value type: {type(msg_dict.get('images'))}")
                    print(f"      🔍 Serialized 'images' length: {len(msg_dict.get('images', []))}")
                    print(f"      🔍 Serialized 'has_images': {msg_dict.get('has_images')}")
                except Exception as e:
                    print(f"      ⚠️ Error checking serialization: {e}")
            elif proc_msg.message_metadata and proc_msg.message_metadata.get("images"):
                print(f"   ⚠️ Message {proc_msg.id} has images in metadata but not in top-level field")
        
        return ConversationDetailResponse(
            conversation=ConversationResponse(
                id=conversation.id,
                user_id=conversation.user_id,
                course_id=conversation.course_id,
                title=conversation.title,
                created_at=conversation.created_at,
                updated_at=conversation.updated_at,
                is_active=conversation.is_active,
                message_count=len(messages)
            ),
            messages=processed_messages,
            stats=stats
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Failed to get conversation detail: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/conversations/{user_id}/{conversation_id}")
async def delete_conversation(
    user_id: int,
    conversation_id: int,
    db: Session = Depends(get_db)
):
    """
    🗑️ Delete (soft) a conversation
    
    Marks conversation as inactive. Messages are preserved for analytics.
    """
    try:
        conversation = chat_history_service.get_conversation(db, conversation_id)
        
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        if conversation.user_id != user_id:
            raise HTTPException(status_code=403, detail="Access denied")
        
        success = chat_history_service.delete_conversation(db, conversation_id)
        
        return {
            "success": success,
            "message": "Conversation deleted successfully" if success else "Failed to delete"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Failed to delete conversation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Message Management Endpoints ====================

@router.post("/conversations/{conversation_id}/messages")
async def add_message_to_conversation(
    conversation_id: int,
    request: dict,
    db: Session = Depends(get_db)
):
    """
    💬 Add a message to a conversation
    
    Used to save YouTube video messages, quiz messages, etc. to conversations.
    
    **Request Body:**
    ```
    {
      "role": "user" or "assistant",
      "content": "Message content",
      "metadata": {
        "youtube_videos": [...],
        "quiz_data": {...}
      }
    }
    ```
    """
    try:
        conversation = chat_history_service.get_conversation(db, conversation_id)
        
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        role = request.get("role")
        content = request.get("content", "")
        message_metadata = request.get("metadata")
        
        if role == "user":
            message = chat_history_service.add_user_message(
                db=db,
                conversation_id=conversation_id,
                content=content
            )
        else:
            message = chat_history_service.add_assistant_message(
                db=db,
                conversation_id=conversation_id,
                content=content,
                message_metadata=message_metadata
            )
        
        return MessageResponse(
            id=message.id,
            conversation_id=message.conversation_id,
            role=message.role,
            content=message.content,
            created_at=message.created_at,
            sources=message.sources,
            model=message.model,
            response_time_ms=message.response_time_ms,
            total_tokens=message.total_tokens,
            message_metadata=message.message_metadata
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Failed to add message to conversation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Feedback Endpoints ====================

@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    request: FeedbackRequest,
    db: Session = Depends(get_db)
):
    """
    ⭐ Submit feedback on a response
    
    Help improve the system by providing feedback on answer quality.
    """
    try:
        feedback = chat_history_service.add_feedback(
            db=db,
            message_id=request.message_id,
            user_id=request.user_id,
            rating=request.rating,
            is_helpful=request.is_helpful,
            feedback_text=request.feedback_text
        )
        
        return FeedbackResponse(
            id=feedback.id,
            message_id=feedback.message_id,
            user_id=feedback.user_id,
            rating=feedback.rating,
            is_helpful=feedback.is_helpful,
            feedback_text=feedback.feedback_text,
            created_at=feedback.created_at
        )
    
    except Exception as e:
        logger.error(f"❌ Failed to submit feedback: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Utility Endpoints ====================

@router.get("/health")
async def health():
    """Health check endpoint with system information"""
    # Get primary LLM model
    primary_llm = (
        settings.huggingface_model 
        if (rag_service.llm_service.use_hf and rag_service.llm_service.hf_service) 
        else rag_service.llm_service.ollama_model
    )
    
    # Get embedding model
    embedding_model = getattr(rag_service.embedding_service, 'model', settings.embedding_model)
    
    return {
        "status": "healthy",
        "service": "advanced-rag-query-with-memory",
        "version": "3.0.0",
        "cache_size": len(cache_service.cache),
        "model": primary_llm,
        "embedding_model": embedding_model,
        "features": {
            "query_rewriting": ["hyde", "step_back", "multi_query", "decompose"],
            "self_rag": True,
            "hybrid_search": True,
            "chunk_merging": True,
            "caching": True,
            "rrf_fusion": True,
            "smart_reranking": True,
            "conversation_memory": True,
            "memory_size": 5,
            "feedback_collection": True
        }
    }


@router.post("/stream")
async def query_rag_stream(
    request: QueryRequest,
    db: Session = Depends(get_db),
    use_hybrid: bool = QueryParam(True, description="Enable hybrid search"),
    merge_chunks: bool = QueryParam(True, description="Merge small adjacent chunks"),
    rewrite_strategy: str = QueryParam(None, description="Query rewriting strategy"),
    use_query_expansion: Union[str, bool, None] = QueryParam(None),
    use_self_reflection: bool = QueryParam(True, description="Enable Self-RAG validation"),
    use_unified_search: bool = QueryParam(True, description="Enable unified multi-modal search"),
    include_images: Union[str, bool, None] = QueryParam(None),
    use_cache: bool = QueryParam(True, description="Enable query result caching")
):
    """
    🚀 Stream RAG Query Results
    
    Returns Server-Sent Events (SSE) stream with:
    - Status updates (retrieving, processing, generating)
    - Sources as they're found
    - Answer chunks as they're generated
    
    Use this for better perceived latency on long-running queries.
    """
    try:
        # Convert string query parameters to proper boolean types
        use_query_expansion_bool = parse_optional_bool_param(use_query_expansion)
        include_images_bool = parse_optional_bool_param(include_images)
        
        logger.info(f"📥 Streaming query received | course={request.course_id} | user={request.user_id} | q={request.question[:50]}...")
        
        # Stream results
        async def generate():
            async for event in streaming_rag_service.query_stream(
                question=request.question,
                course_id=request.course_id,
                top_k=request.top_k,
                use_hybrid=use_hybrid,
                merge_chunks=merge_chunks,
                rewrite_strategy=rewrite_strategy,
                use_query_expansion=use_query_expansion_bool,
                use_self_reflection=use_self_reflection,
                use_unified_search=use_unified_search,
                include_images=include_images_bool,
                db=db if request.user_id else None,
                user_id=request.user_id,
                conversation_id=request.conversation_id,
                use_memory=request.use_memory if request.use_memory is not None else True
            ):
                yield event
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"  # Disable nginx buffering
            }
        )
    
    except Exception as e:
        logger.error(f"❌ Streaming query failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Streaming RAG query failed: {str(e)}"
        )


@router.post("/cache/clear")
async def clear_cache():
    """Clear all cached query results"""
    cache_size = len(cache_service.cache)
    cache_service.clear()
    logger.info(f"🗑️ Cache cleared: {cache_size} entries removed")
    return {
        "message": "Cache cleared successfully",
        "entries_cleared": cache_size,
        "timestamp": cache_service._get_timestamp()
    }


@router.get("/cache/stats")
async def cache_stats():
    """Get detailed cache statistics"""
    return {
        "total_entries": len(cache_service.cache),
        "ttl_minutes": cache_service.ttl.total_seconds() / 60,
        "max_size": "unlimited",
        "hit_rate": "tracked_per_request"
    }


@router.get("/strategies")
async def list_strategies():
    """
    List all available query rewriting strategies with descriptions
    """
    return {
        "strategies": {
            "none": {
                "description": "Direct retrieval without query modification",
                "best_for": "Simple, clear questions",
                "speed": "fastest"
            },
            "hyde": {
                "description": "Hypothetical Document Embeddings - generates hypothetical answer first",
                "best_for": "Definitions, concepts, 'what is' questions",
                "speed": "slow (+2-3s)",
                "accuracy_boost": "+30%"
            },
            "step_back": {
                "description": "Abstracts query to higher-level concepts",
                "best_for": "Complex topics, 'how' and 'why' questions",
                "speed": "medium (+1-2s)",
                "accuracy_boost": "+25%"
            },
            "multi_query": {
                "description": "Generates 3 diverse query variations",
                "best_for": "Comparisons, multi-aspect questions",
                "speed": "slow (+2-4s)",
                "accuracy_boost": "+35%"
            },
            "decompose": {
                "description": "Breaks complex questions into sub-questions",
                "best_for": "Multi-part questions, processes",
                "speed": "slow (+3-5s)",
                "accuracy_boost": "+30%"
            }
        },
        "recommendation": {
            "default": "none or hyde",
            "complex_questions": "step_back or decompose",
            "comparisons": "multi_query",
            "definitions": "hyde"
        }
    }


@router.get("/metrics")
async def get_metrics():
    """Get system performance metrics"""
    # Get primary LLM model
    primary_llm = (
        settings.huggingface_model 
        if (rag_service.llm_service.use_hf and rag_service.llm_service.hf_service) 
        else rag_service.llm_service.ollama_model
    )
    
    # Get embedding model
    embedding_model = getattr(rag_service.embedding_service, 'model', settings.embedding_model)
    
    return {
        "service": "advanced-rag-with-memory",
        "uptime": "calculated_dynamically",
        "cache": {
            "size": len(cache_service.cache),
            "ttl_minutes": 30
        },
        "models": {
            "llm": primary_llm,
            "embedding": embedding_model
        },
        "memory": {
            "enabled": True,
            "default_size": 5,
            "storage": "PostgreSQL"
        },
        "average_response_times": {
            "simple_query": "12-15s",
            "hyde": "14-18s",
            "step_back": "13-16s",
            "multi_query": "16-20s",
            "cached": "0.05s"
        }
    }


@router.get("/metrics/prometheus")
async def prometheus_metrics():
    """Export metrics in Prometheus format"""
    from services.observability import performance_metrics
    from fastapi.responses import Response
    
    stats = performance_metrics.get_all_stats()
    
    lines = []
    for metric_name, values in stats.items():
        if values and values.get('count', 0) > 0:
            metric_safe = metric_name.replace('.', '_').replace('-', '_')
            lines.append(f"# HELP rag_{metric_safe} RAG pipeline metric")
            lines.append(f"# TYPE rag_{metric_safe} gauge")
            lines.append(f'rag_{metric_safe}_p50 {values.get("p50", 0)}')
            lines.append(f'rag_{metric_safe}_p95 {values.get("p95", 0)}')
            lines.append(f'rag_{metric_safe}_p99 {values.get("p99", 0)}')
            lines.append(f'rag_{metric_safe}_mean {values.get("mean", 0)}')
            lines.append(f'rag_{metric_safe}_count {values.get("count", 0)}')
    
    if not lines:
        lines.append("# No metrics collected yet")
    
    return Response(
        content="\n".join(lines),
        media_type="text/plain; version=0.0.4"
    )


# ==================== YouTube & Quiz Endpoints ====================

@router.post("/youtube")
async def search_youtube_video(
    request: QueryRequest,
    max_results: int = QueryParam(5, ge=1, le=10, description="Number of videos to return (1-10)")
):
    """
    🎥 Search for relevant YouTube videos based on the user's search query
    
    Uses the question/search query to find related YouTube videos.
    Returns up to 5 videos by default.
    YouTube API key is configured in settings.
    """
    try:
        # Use the question as the search query
        search_query = request.question.strip()
        logger.info(f"🎥 YouTube search request: {search_query[:50]}... (max: {max_results})")
        
        if not search_query:
            raise HTTPException(status_code=400, detail="Search query cannot be empty")
        
        videos = youtube_service.search_videos(search_query, max_results=max_results)
        
        if not videos:
            return {
                "success": False,
                "message": "No relevant YouTube videos found",
                "videos": [],
                "search_query": search_query
            }
        
        return {
            "success": True,
            "videos": videos,
            "count": len(videos),
            "search_query": search_query
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ YouTube search failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"YouTube search failed: {str(e)}")


@router.get("/course/{course_id}/files")
async def get_course_files_for_quiz(course_id: int):
    """
    📚 Get available PDF files/lectures for a course to generate quiz from
    
    Returns list of PDF files with their IDs and names that can be used for quiz generation.
    This endpoint should be called via API Gateway which will proxy to PDF processor service.
    """
    try:
        logger.info(f"📚 Getting PDF files for course {course_id} for quiz generation")
        
        # This endpoint is meant to be called from API Gateway
        # API Gateway will proxy to PDF processor service
        # For now, fallback to Milvus to get files that have been processed
        files = rag_service.milvus_service.get_course_files(str(course_id))
        
        logger.info(f"✅ Found {len(files)} files for course {course_id}")
        return {
            "success": True,
            "course_id": course_id,
            "files": files
        }
    
    except Exception as e:
        logger.error(f"❌ Failed to get course files: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get course files: {str(e)}")


@router.post("/quiz")
async def generate_quiz(
    request: QueryRequest,
    num_questions: int = QueryParam(10, ge=10, le=50, description="Number of quiz questions (10-50)"),
    file_id: Optional[int] = QueryParam(None, description="Optional: Generate quiz from specific file/lecture")
):
    """
    📝 Generate a quiz based on course content
    
    - Can generate 10-50 questions
    - Can filter by specific file/lecture if file_id is provided
    - Uses RAG to retrieve relevant context, then generates quiz questions
    """
    try:
        logger.info(f"📝 Quiz generation: course={request.course_id}, file_id={file_id}, num_questions={num_questions}")
        
        # Build search query - if file_id provided, we'll filter by it
        search_query = request.question if request.question else "جميع محتويات المادة"
        
        # Retrieve context - use larger top_k for more comprehensive quiz
        top_k_for_quiz = min(num_questions * 2, 50)  # Get more context for larger quizzes
        
        logger.info(f"📝 Quiz generation: course={request.course_id}, file_id={file_id}, num_questions={num_questions}")
        
        rag_result = await rag_service.query(
            question=search_query,
            course_id=request.course_id,
            top_k=top_k_for_quiz,
            use_hybrid=True,
            merge_chunks=True,
            rewrite_strategy=None,
            use_self_reflection=False,
            db=None,
            user_id=None,
            conversation_id=None,
            use_memory=False,
            generate_suggestions=False,
            file_id=file_id  # Pass file_id directly to RAG service for filtering at search level
        )
        
        contexts = rag_result.get("sources", [])
        logger.info(f"📄 Retrieved {len(contexts)} chunks for quiz generation (file_id={file_id})")
        
        if not contexts:
            raise HTTPException(
                status_code=404,
                detail=f"No content found for quiz generation. {'File not found or has no content.' if file_id else 'Please ensure the course has processed content.'}"
            )
        
        # Get file name if available from contexts
        file_name = None
        if contexts and file_id:
            for ctx in contexts:
                if str(ctx.get("file_id")) == str(file_id):
                    file_name = ctx.get("name")
                    break
        
        # Generate quiz using LLM
        quiz_result = llm_service.generate_quiz(
            question=search_query,
            contexts=contexts,
            num_questions=num_questions,
            file_id=file_id,
            file_name=file_name
        )
        
        return {
            "success": True,
            "quiz": quiz_result.get("quiz", {}),
            "question": search_query,
            "course_id": request.course_id,
            "file_id": file_id,
            "num_questions": len(quiz_result.get("quiz", {}).get("questions", [])),
            "model": quiz_result.get("model"),
            "total_tokens": quiz_result.get("total_tokens", 0)
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Quiz generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Quiz generation failed: {str(e)}")
