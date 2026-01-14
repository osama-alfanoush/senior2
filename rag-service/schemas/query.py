from pydantic import BaseModel, Field, model_validator
from typing import List, Optional
from datetime import datetime


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question in Arabic/English")
    course_id: int = Field(..., gt=0, description="Course ID")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Number of context chunks")
    
    # Conversation/Memory support
    user_id: Optional[int] = Field(None, description="User ID for chat history")
    conversation_id: Optional[int] = Field(None, description="Existing conversation ID (creates new if not provided)")
    use_memory: Optional[bool] = Field(True, description="Include conversation memory in response")


class SourceChunk(BaseModel):
    chunk_text: str
    score: float
    file_id: int
    chunk_type: str
    chunk_id: int
    distance: Optional[float] = None  # Optional - not all sources have distance (e.g., images, page-linked sources)
    # Image-specific fields
    image_url: Optional[str] = None  # Presigned URL for image
    minio_path: Optional[str] = None  # MinIO path
    caption: Optional[str] = None  # Image caption
    figure_label: Optional[str] = None  # Figure label (e.g., "Figure 1")
    page_number: Optional[int] = None  # Page number where image appears


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    course_id: int
    question: str
    model: str = "none"
    response_time_ms: float
    total_tokens: int = 0
    from_cache: Optional[bool] = False
    optimization: Optional[dict] = None
    
    # Conversation info
    conversation_id: Optional[int] = None
    message_id: Optional[int] = None
    has_memory: Optional[bool] = False
    follow_up_suggestions: Optional[List[str]] = None
    
    # Image sources (separate from text sources)
    image_sources: Optional[List[SourceChunk]] = None
    text_sources: Optional[List[SourceChunk]] = None
    has_images: Optional[bool] = False
    
    class Config:
        extra = "allow"  # Allow extra fields


# ==================== Conversation Schemas ====================

class ConversationCreate(BaseModel):
    user_id: int = Field(..., gt=0, description="User ID")
    course_id: int = Field(..., gt=0, description="Course ID")
    title: Optional[str] = Field(None, max_length=255, description="Optional conversation title")


class ConversationResponse(BaseModel):
    id: int
    user_id: int
    course_id: int
    title: Optional[str]
    created_at: datetime
    updated_at: datetime
    is_active: bool
    message_count: Optional[int] = 0
    
    class Config:
        from_attributes = True


class MessageResponse(BaseModel):
    id: int
    conversation_id: int
    role: str
    content: str
    created_at: datetime
    sources: Optional[List[dict]] = None
    model: Optional[str] = None
    response_time_ms: Optional[float] = None
    total_tokens: Optional[int] = None
    message_metadata: Optional[dict] = None  # YouTube videos, quiz data, images, etc.
    
    # Top-level image fields for easy frontend access (computed from message_metadata)
    images: Optional[List[dict]] = Field(default_factory=list)  # Default to empty list, not None
    has_images: bool = False
    image_count: int = 0
    
    @model_validator(mode='after')
    def populate_image_fields(self):
        """Populate image fields from message_metadata if not already set"""
        # Only populate if images field is empty and message_metadata has images
        if (not self.images or len(self.images) == 0) and self.message_metadata and isinstance(self.message_metadata, dict):
            metadata_images = self.message_metadata.get("images", [])
            if metadata_images:
                self.images = metadata_images
                self.has_images = self.message_metadata.get("has_images", False)
                self.image_count = self.message_metadata.get("image_count", 0)
        return self
    
    class Config:
        from_attributes = True


class ConversationDetailResponse(BaseModel):
    conversation: ConversationResponse
    messages: List[MessageResponse]
    stats: Optional[dict] = None


class ConversationListResponse(BaseModel):
    conversations: List[ConversationResponse]
    total: int


# ==================== Feedback Schemas ====================

class FeedbackRequest(BaseModel):
    message_id: int = Field(..., gt=0, description="Message ID to provide feedback on")
    user_id: int = Field(..., gt=0, description="User ID")
    rating: Optional[int] = Field(None, ge=1, le=5, description="Rating 1-5 stars")
    is_helpful: Optional[bool] = Field(None, description="Was the response helpful?")
    feedback_text: Optional[str] = Field(None, max_length=1000, description="Optional feedback text")


class FeedbackResponse(BaseModel):
    id: int
    message_id: int
    user_id: int
    rating: Optional[int]
    is_helpful: Optional[bool]
    feedback_text: Optional[str]
    created_at: datetime
    
    class Config:
        from_attributes = True
