from typing import List, Dict, Optional
from sqlalchemy.orm import Session
from sqlalchemy import desc
import logging
from datetime import datetime

from database.models import Conversation, ChatMessage, UserFeedback
from config import settings

logger = logging.getLogger(__name__)


class ChatHistoryService:
    """Service for managing chat history and conversation memory"""
    
    def __init__(self, memory_size: int = None):
        """
        Initialize chat history service
        
        Args:
            memory_size: Number of recent messages to include in memory (default from config)
        """
        self.memory_size = memory_size or settings.memory_size
        logger.info(f"✅ ChatHistoryService initialized with memory_size={self.memory_size}")
    
    # ==================== Conversation Management ====================
    
    def create_conversation(
        self, 
        db: Session, 
        user_id: int, 
        course_id: int, 
        title: Optional[str] = None
    ) -> Conversation:
        """Create a new conversation session"""
        conversation = Conversation(
            user_id=user_id,
            course_id=course_id,
            title=title
        )
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
        logger.info(f"📝 Created conversation {conversation.id} for user {user_id}, course {course_id}")
        return conversation
    
    def get_conversation(self, db: Session, conversation_id: int) -> Optional[Conversation]:
        """Get a conversation by ID"""
        return db.query(Conversation).filter(
            Conversation.id == conversation_id,
            Conversation.is_active == True
        ).first()
    
    def get_user_conversations(
        self, 
        db: Session, 
        user_id: int, 
        course_id: Optional[int] = None,
        limit: int = 20
    ) -> List[Conversation]:
        """Get all conversations for a user, optionally filtered by course"""
        query = db.query(Conversation).filter(
            Conversation.user_id == user_id,
            Conversation.is_active == True
        )
        
        if course_id:
            query = query.filter(Conversation.course_id == course_id)
        
        return query.order_by(desc(Conversation.updated_at)).limit(limit).all()
    
    def get_or_create_conversation(
        self, 
        db: Session, 
        user_id: int, 
        course_id: int,
        conversation_id: Optional[int] = None
    ) -> Conversation:
        """Get existing conversation or create a new one"""
        if conversation_id:
            conversation = self.get_conversation(db, conversation_id)
            if conversation:
                return conversation
        
        return self.create_conversation(db, user_id, course_id)
    
    def update_conversation_title(
        self, 
        db: Session, 
        conversation_id: int, 
        title: str
    ) -> Optional[Conversation]:
        """Update conversation title (auto-generated from first message)"""
        conversation = self.get_conversation(db, conversation_id)
        if conversation:
            conversation.title = title[:255]  # Truncate if too long
            db.commit()
            db.refresh(conversation)
        return conversation
    
    def delete_conversation(self, db: Session, conversation_id: int) -> bool:
        """Soft delete a conversation"""
        conversation = self.get_conversation(db, conversation_id)
        if conversation:
            conversation.is_active = False
            db.commit()
            logger.info(f"🗑️ Deleted conversation {conversation_id}")
            return True
        return False
    
    # ==================== Message Management ====================
    
    def add_user_message(
        self, 
        db: Session, 
        conversation_id: int, 
        content: str
    ) -> ChatMessage:
        """Add a user message to the conversation"""
        message = ChatMessage(
            conversation_id=conversation_id,
            role="user",
            content=content,
            question=content
        )
        db.add(message)
        db.commit()
        db.refresh(message)
        
        # Auto-generate title from first message if not set
        conversation = self.get_conversation(db, conversation_id)
        if conversation and not conversation.title:
            # Use first 50 chars of first question as title
            title = content[:50] + ("..." if len(content) > 50 else "")
            self.update_conversation_title(db, conversation_id, title)
        
        logger.debug(f"💬 Added user message to conversation {conversation_id}")
        return message
    
    def add_assistant_message(
        self, 
        db: Session, 
        conversation_id: int, 
        content: str,
        sources: Optional[List[Dict]] = None,
        image_sources: Optional[List[Dict]] = None,
        model: Optional[str] = None,
        response_time_ms: Optional[float] = None,
        total_tokens: Optional[int] = None,
        optimization_info: Optional[Dict] = None,
        message_metadata: Optional[Dict] = None
    ) -> ChatMessage:
        """Add an assistant response to the conversation"""
        # Use both logger and print to ensure visibility
        image_count = len(image_sources) if image_sources else 0
        print(f"\n{'='*80}")
        print(f"📥 add_assistant_message called with {image_count} image_sources")
        print(f"🔍 image_sources type: {type(image_sources)}, is None: {image_sources is None}")
        logger.info(f"📥 add_assistant_message called with {image_count} image_sources")
        
        if image_sources and len(image_sources) > 0:
            print(f"🔍 First image keys: {list(image_sources[0].keys()) if image_sources[0] else 'empty'}")
            print(f"🔍 First image chunk_id: {image_sources[0].get('chunk_id') if image_sources[0] else 'N/A'}")
            print(f"🔍 First image has image_url: {'Yes' if image_sources[0].get('image_url') else 'No'}")
        
        # Simplify text sources for storage (remove large embeddings if any)
        simplified_sources = None
        if sources:
            simplified_sources = [
                {
                    "chunk_text": s.get("chunk_text", "")[:500],  # Truncate for storage
                    "score": s.get("score", 0),
                    "chunk_type": s.get("chunk_type", "unknown"),
                    "file_id": s.get("file_id", 0),
                    "chunk_id": s.get("chunk_id", 0),
                    "page_number": s.get("page_number")
                }
                for s in sources[:10]  # Store top 10 text sources
            ]
        
        # Save image sources with full metadata (including presigned URLs)
        simplified_images = None
        print(f"🔍 Checking image_sources: type={type(image_sources)}, is None={image_sources is None}, length={len(image_sources) if image_sources else 'N/A'}")
        logger.info(f"🔍 Checking image_sources: type={type(image_sources)}, is None={image_sources is None}, length={len(image_sources) if image_sources else 'N/A'}")
        
        if image_sources and len(image_sources) > 0:
            print(f"   📸 Processing {len(image_sources)} image sources for storage...")
            logger.info(f"   📸 Processing {len(image_sources)} image sources for storage...")
            simplified_images = []
            for img in image_sources:
                img_dict = {
                    "chunk_id": img.get("chunk_id"),
                    "image_url": img.get("image_url"),  # Presigned URL
                    "minio_path": img.get("minio_path"),  # For regenerating URLs if needed
                    "caption": img.get("caption") or img.get("chunk_text", ""),
                    "figure_label": img.get("figure_label"),
                    "page_number": img.get("page_number"),
                    "score": img.get("score", 0),
                    "chunk_type": img.get("chunk_type", "extracted_image"),
                    "file_id": img.get("file_id", 0),
                    "course_id": img.get("course_id"),  # Add course_id for reference
                    "image_type": img.get("image_type", "extracted")
                }
                simplified_images.append(img_dict)
            print(f"   ✅ Prepared {len(simplified_images)} images for storage")
            logger.info(f"   ✅ Prepared {len(simplified_images)} images for storage")
        else:
            print(f"   ℹ️  No image sources provided (image_sources is None or empty)")
            logger.info(f"   ℹ️  No image sources provided (image_sources is None or empty)")
        
        # Store images in message_metadata if not already set
        if message_metadata is None:
            message_metadata = {}
        
        # Add images to metadata (always set, even if empty, so frontend can check)
        if simplified_images and len(simplified_images) > 0:
            message_metadata["images"] = simplified_images
            message_metadata["has_images"] = True
            message_metadata["image_count"] = len(simplified_images)
            print(f"   ✅ Added {len(simplified_images)} images to message_metadata")
            logger.info(f"   ✅ Added {len(simplified_images)} images to message_metadata")
            # Debug: Print first image to verify structure
            if simplified_images:
                first = simplified_images[0]
                print(f"   🔍 First image in metadata: chunk_id={first.get('chunk_id')}, page={first.get('page_number')}, has_url={'Yes' if first.get('image_url') else 'No'}")
        else:
            message_metadata["images"] = []  # Always set to empty list, not None
            message_metadata["has_images"] = False
            message_metadata["image_count"] = 0
            print(f"   ℹ️  No images to add to message_metadata")
            logger.info(f"   ℹ️  No images to add to message_metadata")
        
        message = ChatMessage(
            conversation_id=conversation_id,
            role="assistant",
            content=content,
            sources=simplified_sources,
            model=model,
            response_time_ms=response_time_ms,
            total_tokens=total_tokens,
            optimization_info=optimization_info,
            message_metadata=message_metadata
        )
        db.add(message)
        db.commit()
        db.refresh(message)
        
        image_count = len(simplified_images) if simplified_images else 0
        print(f"\n{'='*80}")
        print(f"🤖 Added assistant message to conversation {conversation_id}")
        print(f"   📊 Message details: {image_count} images, {len(simplified_sources) if simplified_sources else 0} text sources")
        print(f"   📝 Message ID: {message.id}")
        print(f"   📝 Message metadata keys: {list(message.message_metadata.keys()) if message.message_metadata else 'None'}")
        if message.message_metadata and 'images' in message.message_metadata:
            saved_images = message.message_metadata['images']
            print(f"   📸 Images in saved message: {len(saved_images) if saved_images else 0}")
            if saved_images and len(saved_images) > 0:
                print(f"   🔍 First saved image: chunk_id={saved_images[0].get('chunk_id')}, page={saved_images[0].get('page_number')}")
        print(f"{'='*80}\n")
        
        logger.info(f"🤖 Added assistant message to conversation {conversation_id}")
        logger.info(f"   📊 Message details: {image_count} images, {len(simplified_sources) if simplified_sources else 0} text sources")
        logger.info(f"   📝 Message ID: {message.id}")
        if image_count > 0:
            logger.info(f"   📸 Images saved in message_metadata: {image_count}")
            # Log first image details for debugging
            if simplified_images and len(simplified_images) > 0:
                first_img = simplified_images[0]
                logger.info(f"      First image: chunk_id={first_img.get('chunk_id')}, page={first_img.get('page_number')}, has_url={'Yes' if first_img.get('image_url') else 'No'}")
        return message
    
    def get_conversation_messages(
        self, 
        db: Session, 
        conversation_id: int,
        limit: Optional[int] = None
    ) -> List[ChatMessage]:
        """Get all messages in a conversation"""
        query = db.query(ChatMessage).filter(
            ChatMessage.conversation_id == conversation_id
        ).order_by(ChatMessage.created_at)
        
        if limit:
            query = query.limit(limit)
        
        return query.all()
    
    # ==================== Memory for RAG ====================
    
    def get_conversation_memory(
        self, 
        db: Session, 
        conversation_id: int,
        memory_size: Optional[int] = None
    ) -> List[Dict]:
        """
        Get the last N messages for RAG memory context
        
        Returns list of dicts with 'role' and 'content' keys
        """
        size = memory_size or self.memory_size
        
        # Get last N messages ordered by creation time (newest first, then reverse)
        messages = db.query(ChatMessage).filter(
            ChatMessage.conversation_id == conversation_id
        ).order_by(desc(ChatMessage.created_at)).limit(size).all()
        
        # Reverse to get chronological order
        messages = messages[::-1]
        
        return [
            {
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.created_at.isoformat() if msg.created_at else None
            }
            for msg in messages
        ]
    
    def get_adaptive_memory_size(
        self,
        db: Session,
        conversation_id: int
    ) -> int:
        """
        Get adaptive memory size based on conversation characteristics
        
        Returns:
            Adaptive memory size (3-8 messages)
        """
        messages = self.get_conversation_messages(db, conversation_id, limit=10)
        
        if len(messages) <= 3:
            return 3  # Early conversation, less context needed
        
        # Detect topic changes
        recent_messages = messages[-5:] if len(messages) >= 5 else messages
        topic_changes = self._detect_topic_changes(recent_messages)
        
        # More memory for same topic (ongoing discussion)
        if topic_changes == 0:
            return 8  # Same topic, more context helpful
        
        # Less memory if topic changed
        if topic_changes >= 2:
            return 3  # Fresh topic, less baggage
        
        return 5  # Default
    
    def _detect_topic_changes(self, messages: List) -> int:
        """
        Detect number of topic changes in recent messages
        
        Simple keyword-based detection - in production use semantic similarity
        """
        if len(messages) < 2:
            return 0
        
        # Extract keywords from each message
        keywords_sets = []
        for msg in messages:
            content = msg.content.lower() if hasattr(msg, 'content') else str(msg).lower()
            # Simple keyword extraction (first 5 words)
            keywords = set(content.split()[:5])
            keywords_sets.append(keywords)
        
        # Count topic changes (when keywords don't overlap)
        changes = 0
        for i in range(len(keywords_sets) - 1):
            overlap = len(keywords_sets[i] & keywords_sets[i + 1])
            if overlap < 2:  # Less than 2 common keywords = topic change
                changes += 1
        
        return changes
    
    def format_memory_for_prompt(
        self, 
        db: Session, 
        conversation_id: int,
        memory_size: Optional[int] = None
    ) -> str:
        """
        Format conversation memory as a string for LLM prompt
        
        Uses adaptive memory size if memory_size not specified
        
        Returns formatted string of recent conversation history
        """
        # Use adaptive memory if not specified
        if memory_size is None:
            memory_size = self.get_adaptive_memory_size(db, conversation_id)
        
        memory = self.get_conversation_memory(db, conversation_id, memory_size)
        
        if not memory:
            return ""
        
        formatted_parts = ["📜 سجل المحادثة السابقة:"]
        
        for msg in memory:
            if msg["role"] == "user":
                formatted_parts.append(f"👤 الطالب: {msg['content']}")
            else:
                # Truncate long assistant responses in memory
                content = msg['content']
                if len(content) > 300:
                    content = content[:300] + "..."
                formatted_parts.append(f"🤖 المساعد: {content}")
        
        formatted_parts.append("")  # Empty line before current question
        
        return "\n".join(formatted_parts)
    
    # ==================== Feedback Management ====================
    
    def add_feedback(
        self, 
        db: Session, 
        message_id: int, 
        user_id: int,
        rating: Optional[int] = None,
        is_helpful: Optional[bool] = None,
        feedback_text: Optional[str] = None
    ) -> UserFeedback:
        """Add user feedback on a response"""
        feedback = UserFeedback(
            message_id=message_id,
            user_id=user_id,
            rating=rating,
            is_helpful=is_helpful,
            feedback_text=feedback_text
        )
        db.add(feedback)
        db.commit()
        db.refresh(feedback)
        logger.info(f"⭐ Added feedback for message {message_id}")
        return feedback
    
    # ==================== Analytics ====================
    
    def get_conversation_stats(self, db: Session, conversation_id: int) -> Dict:
        """Get statistics for a conversation"""
        messages = self.get_conversation_messages(db, conversation_id)
        
        user_messages = [m for m in messages if m.role == "user"]
        assistant_messages = [m for m in messages if m.role == "assistant"]
        
        total_tokens = sum(m.total_tokens or 0 for m in assistant_messages)
        avg_response_time = 0
        if assistant_messages:
            times = [m.response_time_ms for m in assistant_messages if m.response_time_ms]
            avg_response_time = sum(times) / len(times) if times else 0
        
        return {
            "total_messages": len(messages),
            "user_messages": len(user_messages),
            "assistant_messages": len(assistant_messages),
            "total_tokens_used": total_tokens,
            "avg_response_time_ms": round(avg_response_time, 2)
        }

