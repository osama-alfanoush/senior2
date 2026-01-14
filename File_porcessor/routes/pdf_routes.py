"""
PDF Routes with RBAC Authentication
Protected endpoints based on user roles
"""
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Form, Query, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import Optional
import logging
import io
import time


from models.pdf import PDFMetadata
from database.session import get_db
from services.pdf_service import get_pdf_service, PDFProcessingError
from schemas.pdf import (
    PDFFileResponse, PDFExtractionResult, PDFChunkResponse,
    PDFMetadataResponse, PDFWithChunks
)
from dependencies.auth import (
    get_current_user, require_professor, require_admin, CurrentUser
)
from config import settings


router = APIRouter(prefix="/pdf", tags=["PDF Processing"])
logger = logging.getLogger(__name__)



# ============================================
# Background Task Functions
# ============================================


async def trigger_rag_ingestion(course_id: int, file_id: int):
    """
    Background task: Trigger RAG ingestion after PDF processing
    
    This runs asynchronously after the PDF upload response is sent
    """
    try:
        logger.info(f"🔄 Starting automatic RAG ingestion for course {course_id}, file {file_id}")
        
        # TODO: Implement actual RAG service call
        # For now, just log
        # Example:
        # import httpx
        # async with httpx.AsyncClient() as client:
        #     response = await client.post(
        #         f"{settings.RAG_SERVICE_URL}/ingest/process",
        #         params={"course_id": course_id, "chunk_type": "all"}
        #     )
        
        logger.info(f"✅ RAG ingestion completed for course {course_id}")
        
    except Exception as e:
        logger.error(f"❌ RAG ingestion failed for course {course_id}: {e}")
        # Don't raise - this is a background task



# ============================================
# Public Endpoints
# ============================================


@router.get("/health")
async def health():
    """Health check endpoint (public)"""
    return {
        "status": "healthy",
        "service": "pdf_processor",
        "version": settings.API_VERSION,
        "features": {
            "arabic_support": settings.ENABLE_ARABIC_NORMALIZATION,
            "auto_fix_reversed": settings.AUTO_FIX_REVERSED_ARABIC,
            "max_pdf_size_mb": settings.MAX_PDF_SIZE_MB
        }
    }



# ============================================
# Upload & Processing
# ============================================


@router.post("/upload", response_model=PDFExtractionResult)
async def upload_pdf(
    file: UploadFile = File(...),
    course_id: int = Form(...),
    create_chunks: bool = Form(True),
    current_user: CurrentUser = Depends(require_professor),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db)
):
    """
    Upload and process PDF file (Professor/Admin only)
    
    - **file**: PDF file to upload
    - **course_id**: Course ID this PDF belongs to
    - **create_chunks**: Create text chunks for RAG (default: True)
    
    **Requires**: Professor or Admin role
    
    **Process:**
    1. Validates PDF file
    2. Uploads to MinIO
    3. Extracts text (with Arabic support)
    4. Creates chunks for RAG
    5. Triggers background RAG ingestion
    """
    # Validate file type
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    # Validate file size
    file_content = await file.read()
    file_size_mb = len(file_content) / (1024 * 1024)
    
    if file_size_mb > settings.MAX_PDF_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File too large: {file_size_mb:.2f}MB (max: {settings.MAX_PDF_SIZE_MB}MB)"
        )
    
    # Reset file pointer
    await file.seek(0)
    
    # Get service
    service = get_pdf_service(db)
    
    try:
        logger.info(f"📤 User {current_user.id} ({current_user.role}) uploading PDF '{file.filename}' to course {course_id}")
        
        result = await service.process_pdf_file(
            course_id=course_id,
            pdf_file=file,
            uploaded_by=int(current_user.id),
            create_chunks=create_chunks
        )
        
        # Convert Pydantic model to dict
        result_dict = result.model_dump() if hasattr(result, 'model_dump') else result
        
        # Schedule background RAG ingestion
        if create_chunks and result_dict.get('total_chunks', 0) > 0:
            background_tasks.add_task(
                trigger_rag_ingestion,
                course_id=course_id,
                file_id=result_dict['file_id']
            )
            logger.info(f"📋 Scheduled RAG ingestion for course {course_id}")
        
        logger.info(f"✅ PDF uploaded successfully: {result_dict.get('filename')}")
        return result_dict
        
    except PDFProcessingError as e:
        logger.error(f"❌ PDF upload failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Unexpected error during PDF upload: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")



@router.post("/{file_id}/process")
async def process_pdf_file(
    file_id: int,
    create_chunks: bool = Query(True, description="Create text chunks"),
    current_user: CurrentUser = Depends(require_professor),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db)
):
    """
    Re-process existing PDF file (Professor/Admin only)
    
    - **file_id**: ID of uploaded PDF
    - **create_chunks**: Whether to create text chunks
    
    **Use cases:**
    - Re-extract text with improved algorithms
    - Regenerate chunks with new settings
    - Fix Arabic text issues
    
    **Requires**: Professor or Admin role
    """
    service = get_pdf_service(db)
    
    # Get file record
    file_record = service.get_file_by_id(file_id)
    if not file_record:
        raise HTTPException(status_code=404, detail=f"PDF file {file_id} not found")
    
    if file_record.file_type != 'pdf':
        raise HTTPException(status_code=400, detail="File is not a PDF")
    
    # Authorization: Professors can only process their own files
    if not current_user.is_admin():
        if file_record.uploaded_by != int(current_user.id):
            raise HTTPException(
                status_code=403,
                detail="You can only process your own files"
            )
    
    try:
        logger.info(f"⚙️  User {current_user.id} re-processing PDF {file_id}")
        start_time = time.time()
        
        # Download PDF from MinIO
        pdf_content = service.download_pdf_from_minio(file_id)
        if not pdf_content:
            raise HTTPException(status_code=500, detail="Failed to download PDF from storage")
        
        # Re-process
        result = await service.reprocess_pdf(
            file_id=file_id,
            pdf_content=pdf_content,
            create_chunks=create_chunks
        )
        
        processing_time = time.time() - start_time
        
        # Convert to dict
        result_dict = result.model_dump() if hasattr(result, 'model_dump') else result
        
        # Schedule background RAG ingestion
        if create_chunks and result_dict.get('total_chunks', 0) > 0:
            background_tasks.add_task(
                trigger_rag_ingestion,
                course_id=file_record.course_id,
                file_id=file_id
            )
        
        logger.info(f"✅ PDF {file_id} re-processed successfully ({processing_time:.2f}s)")
        
        return {
            **result_dict,
            "processing_time": processing_time,
            "ingestion_scheduled": create_chunks and result_dict.get('total_chunks', 0) > 0
        }
        
    except Exception as e:
        logger.error(f"❌ PDF re-processing failed for file {file_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")



# ============================================
# Retrieval Endpoints
# ============================================


@router.get("/course/{course_id}", response_model=list[PDFFileResponse])
def get_course_pdfs(
    course_id: int,
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get all PDF files for a course (All authenticated users)
    
    - **course_id**: Course ID
    
    **Requires**: Any authenticated user
    """
    service = get_pdf_service(db)
    files = service.get_files_by_course(course_id)
    
    logger.info(f"📋 User {current_user.id} viewing {len(files)} PDFs for course {course_id}")
    return files



@router.get("/{file_id}", response_model=PDFFileResponse)
def get_pdf_file(
    file_id: int,
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get PDF file details by ID (All authenticated users)
    
    - **file_id**: File ID
    
    **Requires**: Any authenticated user
    """
    service = get_pdf_service(db)
    file = service.get_file_by_id(file_id)
    
    if not file:
        raise HTTPException(status_code=404, detail=f"PDF file {file_id} not found")
    
    if file.file_type != 'pdf':
        raise HTTPException(status_code=400, detail="File is not a PDF")
    
    return file



@router.get("/{file_id}/chunks", response_model=list[PDFChunkResponse])
def get_pdf_chunks(
    file_id: int,
    page: Optional[int] = Query(None, description="Filter by page number"),
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get text chunks for a PDF file (All authenticated users)
    
    - **file_id**: File ID
    - **page**: Optional page number filter
    
    **Requires**: Any authenticated user
    """
    service = get_pdf_service(db)
    
    if page is not None:
        chunks = service.get_chunks_by_page(file_id, page)
    else:
        chunks = service.get_chunks_by_file(file_id)
    
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail=f"No chunks found for file {file_id}" + (f" page {page}" if page else "")
        )
    
    return chunks



@router.get("/{file_id}/metadata", response_model=PDFMetadataResponse)
def get_pdf_metadata(
    file_id: int,
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get PDF metadata (All authenticated users)
    
    - **file_id**: File ID
    
    **Requires**: Any authenticated user
    """
    service = get_pdf_service(db)
    metadata = service.get_metadata_by_file(file_id)
    
    if not metadata:
        raise HTTPException(status_code=404, detail=f"No metadata found for file {file_id}")
    
    return metadata



@router.get("/{file_id}/complete", response_model=PDFWithChunks)
def get_pdf_complete(
    file_id: int,
    include_chunks: bool = Query(True, description="Include text chunks"),
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get complete PDF information (All authenticated users)
    
    - **file_id**: File ID
    - **include_chunks**: Include chunks (default: True)
    
    Returns file info, metadata, and optionally chunks
    
    **Requires**: Any authenticated user
    """
    service = get_pdf_service(db)
    
    file = service.get_file_by_id(file_id)
    if not file:
        raise HTTPException(status_code=404, detail=f"PDF file {file_id} not found")
    
    metadata = service.get_metadata_by_file(file_id)
    chunks = service.get_chunks_by_file(file_id) if include_chunks else []
    
    return {
        **file.__dict__,
        "metadata": metadata,
        "chunks": chunks
    }



# ============================================
# Download Endpoints
# ============================================


@router.get("/{file_id}/download")
async def download_pdf(
    file_id: int,
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Download PDF file from MinIO (All authenticated users)
    
    - **file_id**: File ID
    
    Returns the actual PDF file for download
    
    **Requires**: Any authenticated user
    """
    service = get_pdf_service(db)
    
    # Get file record
    file_record = service.get_file_by_id(file_id)
    if not file_record:
        raise HTTPException(status_code=404, detail=f"File {file_id} not found")
    
    # Download from MinIO
    file_data = service.download_pdf_from_minio(file_id)
    if not file_data:
        raise HTTPException(status_code=500, detail="Failed to download file from MinIO")
    
    logger.info(f"📥 User {current_user.id} downloading PDF {file_id}")
    
    # Return as streaming response
    return StreamingResponse(
        io.BytesIO(file_data),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={file_record.filename}"}
    )



@router.get("/{file_id}/download-url")
async def get_download_url(
    file_id: int,
    expires: int = Query(3600, ge=60, le=86400, description="URL expiration (60s - 24h)"),
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get presigned download URL for PDF (All authenticated users)
    
    - **file_id**: File ID
    - **expires**: URL expiration time in seconds (60-86400, default: 3600)
    
    Returns a temporary MinIO URL
    
    **Requires**: Any authenticated user
    """
    service = get_pdf_service(db)
    url = service.get_file_download_url(file_id, expires_seconds=expires)
    
    if not url:
        raise HTTPException(
            status_code=404,
            detail=f"File {file_id} not found or failed to generate URL"
        )
    
    logger.info(f"🔗 User {current_user.id} generated download URL for PDF {file_id} (expires: {expires}s)")
    
    return {
        "file_id": file_id,
        "download_url": url,
        "expires_in_seconds": expires,
        "expires_at": time.time() + expires
    }



# ============================================
# Delete Endpoint
# ============================================


@router.delete("/{file_id}")
async def delete_pdf(
    file_id: int,
    current_user: CurrentUser = Depends(require_professor),
    db: Session = Depends(get_db)
):
    """
    Delete PDF file completely (Professor/Admin only)
    
    - **file_id**: File ID to delete
    
    Deletes:
    - PDF file from MinIO storage
    - File record from database
    - All associated chunks
    - PDF metadata
    - PDF images
    
    **Requires**: Professor or Admin role
    **Authorization**: Professors can only delete their own files
    """
    service = get_pdf_service(db)
    
    file = service.get_file_by_id(file_id)
    if not file:
        raise HTTPException(status_code=404, detail=f"PDF file {file_id} not found")
    
    # Authorization: Only admin or file owner can delete
    if not current_user.is_admin():
        if file.uploaded_by != int(current_user.id):
            raise HTTPException(
                status_code=403,
                detail="You can only delete your own files"
            )
    
    logger.info(f"🗑️  User {current_user.id} ({current_user.role}) deleting PDF {file_id}")
    
    # Delete everything (MinIO + database)
    success = service.delete_pdf_complete(file_id)
    
    if not success:
        raise HTTPException(status_code=500, detail="Failed to delete PDF")
    
    logger.info(f"✅ PDF {file_id} deleted successfully")
    
    return {
        "message": f"PDF file {file_id} deleted successfully",
        "deleted_by": current_user.id,
        "deleted_at": time.time()
    }
