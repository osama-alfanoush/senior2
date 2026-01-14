"""
File processing routes (PDF)
Proxy all requests to PDF Processor Service
NOW WITH MinIO DOWNLOAD SUPPORT + ENHANCED ERROR HANDLING
"""
from fastapi import APIRouter, UploadFile, File, Request, HTTPException, Query, Form
from typing import Optional
from fastapi.responses import StreamingResponse
from services.service_client import service_client
from config import settings
import logging


logger = logging.getLogger(__name__)
router = APIRouter()


# ============================================
# Health Check
# ============================================
@router.get("/health")
async def pdf_gateway_health():
    """Check PDF gateway health and processor connectivity"""
    try:
        # Test connection to PDF processor
        result, status = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint="/health",
            method="GET"
        )
        
        return {
            "status": "healthy",
            "service": "pdf_gateway",
            "pdf_processor": {
                "url": settings.PDF_PROCESSOR_URL,
                "status": "connected" if status == 200 else "disconnected",
                "response": result if status == 200 else None
            }
        }
    except Exception as e:
        return {
            "status": "degraded",
            "service": "pdf_gateway",
            "error": str(e)
        }


# ============================================
# Upload PDF
# IMPORTANT: This route must be defined BEFORE /{file_id} routes
# to prevent route conflicts. FastAPI matches routes in order,
# so specific routes like /upload must come before parameterized routes.
# ============================================
@router.get("/upload")
async def upload_file_get_info():
    """
    GET handler for /upload endpoint info
    Returns information about the upload endpoint
    """
    return {
        "message": "This endpoint is for file uploads",
        "method": "POST",
        "endpoint": "/files/upload",
        "required_parameters": {
            "course_id": "Query parameter (integer)",
            "file": "Form data (multipart/form-data)",
            "create_chunks": "Form parameter (boolean, optional, default: true)"
        },
        "example": "POST /files/upload?course_id=79 with multipart/form-data containing the file"
    }

@router.post("/upload")
async def upload_file(
    course_id: int = Query(..., description="Course ID"),
    create_chunks: Optional[bool] = Form(True, description="Create text chunks automatically"),
    file: UploadFile = File(...),
    request: Request = None
):
    """
    Upload and process PDF file to MinIO storage
    
    - **course_id**: Target course ID
    - **create_chunks**: Whether to extract and chunk text (default: true)
    - **file**: PDF file to upload
    
    Returns file metadata, processing info, and MinIO path
    """
    # Validate file is provided
    if not file:
        logger.error("❌ No file provided in upload request")
        raise HTTPException(
            status_code=400,
            detail="No file provided. Please select a file to upload."
        )
    
    # Validate filename exists
    if not file.filename:
        logger.error("❌ File has no filename")
        raise HTTPException(
            status_code=400,
            detail="File has no filename. Please ensure the file has a valid name."
        )
    
    # Ensure create_chunks has a default value if not provided
    if create_chunks is None:
        create_chunks = True
    
    logger.info(f"📄 Uploading PDF: {file.filename} for course: {course_id} (chunks: {create_chunks})")
    
    # Validate file type
    if not file.filename.lower().endswith('.pdf'):
        logger.warning(f"❌ Invalid file type: {file.filename}")
        raise HTTPException(
            status_code=400, 
            detail="Only PDF files are allowed. Please upload a .pdf file"
        )
    
    # Read and validate file size
    try:
        file_content = await file.read()
        if not file_content:
            logger.error("❌ File is empty")
            raise HTTPException(
                status_code=400,
                detail="File is empty. Please upload a valid PDF file."
            )

        file_size_mb = len(file_content) / (1024 * 1024)
        if file_size_mb > settings.MAX_UPLOAD_SIZE_MB:
            logger.warning(f"❌ File too large: {file_size_mb:.1f}MB")
            raise HTTPException(
                status_code=400,
                detail=f"File too large ({file_size_mb:.1f}MB). Maximum allowed: {settings.MAX_UPLOAD_SIZE_MB}MB"
            )
        logger.info(f"📊 File size: {file_size_mb:.2f}MB")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error reading file: {e}", exc_info=True)
        raise HTTPException(
            status_code=400,
            detail=f"Error reading file: {str(e)}"
        )
    
    # Prepare upload - file_content is already bytes
    files = {"file": (file.filename, file_content, file.content_type or "application/pdf")}
    data = {
        "course_id": str(course_id),
        "create_chunks": str(create_chunks).lower()
    }
    
    headers = {}
    if request:
        auth_header = request.headers.get("Authorization")
        if auth_header:
            headers["Authorization"] = auth_header
    
    try:
        # Upload to PDF processor
        result, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint="/pdf/upload",
            method="POST",
            files=files,
            data=data,
            headers=headers
        )
        
        if status_code >= 400:
            logger.error(f"❌ PDF processor returned error: {status_code}")
            raise HTTPException(
                status_code=status_code, 
                detail=result.get("detail", "Upload failed")
            )
        
        file_id = result.get('file_id')
        minio_path = result.get('minio_path', 'N/A')
        chunk_count = result.get('total_chunks', 0)
        
        logger.info(f"✅ PDF uploaded successfully:")
        logger.info(f"   • File ID: {file_id}")
        logger.info(f"   • MinIO Path: {minio_path}")
        logger.info(f"   • Chunks Created: {chunk_count}")

        # 🚀 Automatic RAG ingestion (if chunks were created)
        if create_chunks and chunk_count > 0:
            try:
                import asyncio
                logger.info(f"🔄 Starting automatic RAG ingestion for course {course_id}...")

                # Run in background (don't wait)
                asyncio.create_task(
                    service_client.proxy_request(
                        service_url=settings.RAG_INGEST_URL,
                        endpoint="/ingest/process",
                        method="POST",
                        params={
                            "course_id": course_id,
                            "chunk_type": "all"
                        },
                        headers=headers
                    )
                )

                result["rag_ingestion"] = "started"
                logger.info(f"✅ Automatic RAG ingestion initiated for course {course_id}")

            except Exception as e:
                logger.warning(f"⚠️ Failed to start automatic RAG ingestion: {e}")
                result["rag_ingestion"] = "failed"

        return result
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Upload error: {e}", exc_info=True)
        error_detail = str(e)
        # Provide more helpful error messages
        if "required" in error_detail.lower() or "missing" in error_detail.lower():
            raise HTTPException(
                status_code=400,
                detail=f"Missing required parameter: {error_detail}"
            )
        raise HTTPException(
            status_code=500, 
            detail=f"Upload failed: {error_detail}"
        )


# ============================================
# Get Course PDFs
# ============================================
@router.get("/course/{course_id}")
async def get_course_files(course_id: int, request: Request):
    """
    Get all PDF files for a specific course
    
    Returns list of PDF files with metadata
    """
    try:
        logger.info(f"📂 Getting PDF files for course: {course_id}")
        headers = {"Authorization": request.headers.get("Authorization", "")}
        
        result, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint=f"/pdf/course/{course_id}",
            method="GET",
            headers=headers
        )
        
        if status_code >= 400:
            logger.error(f"❌ Failed to get files for course {course_id}")
            raise HTTPException(
                status_code=status_code, 
                detail=result.get("detail", "Failed to retrieve course files")
            )
        
        file_count = len(result) if isinstance(result, list) else 0
        logger.info(f"✅ Retrieved {file_count} PDF file(s) for course {course_id}")
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting course files: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, 
            detail=f"Failed to retrieve files: {str(e)}"
        )


# ============================================
# Get PDF Details
# IMPORTANT: This route must come AFTER specific routes like /upload
# to prevent route conflicts. FastAPI matches by HTTP method first,
# so GET /upload won't match POST /upload, but will try to match GET /{file_id}
# ============================================
@router.get("/{file_id}")
async def get_file(file_id: int, request: Request):
    """
    Get PDF file details by ID
    
    Returns file metadata (filename, size, course, upload date, etc.)
    
    Note: This route will NOT match "/upload" because that's a POST route.
    If you see errors about "upload" being parsed as file_id, check that
    the request is using POST method, not GET.
    """
    logger.info(f"📄 Getting PDF details: {file_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    try:
        result, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint=f"/pdf/{file_id}",
            method="GET",
            headers=headers
        )
        
        if status_code >= 400:
            raise HTTPException(
                status_code=status_code, 
                detail=result.get("detail", "PDF not found")
            )
        
        logger.info(f"✅ PDF details retrieved: {file_id}")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting PDF: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# Download PDF (Stream)
# ============================================
@router.get("/{file_id}/download")
async def download_file(file_id: int, request: Request):
    """
    Download PDF file from MinIO storage (streamed response)
    
    Best for: Small to medium files, when you need server-side validation
    Returns: PDF file content as streaming response
    """
    logger.info(f"⬇️ Downloading PDF: {file_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    import httpx
    async with httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT) as client:
        try:
            response = await client.get(
                f"{settings.PDF_PROCESSOR_URL}/pdf/{file_id}/download",
                headers=headers
            )
            
            if response.status_code >= 400:
                logger.error(f"❌ Download failed: HTTP {response.status_code}")
                raise HTTPException(
                    status_code=response.status_code,
                    detail="Download failed"
                )
            
            content_type = response.headers.get("content-type", "application/pdf")
            content_disposition = response.headers.get("content-disposition", "")
            content_size = len(response.content)
            
            logger.info(f"✅ PDF downloaded: {file_id} ({content_size / 1024 / 1024:.2f}MB)")
            
            return StreamingResponse(
                iter([response.content]),
                media_type=content_type,
                headers={
                    "Content-Disposition": content_disposition,
                    "Content-Length": str(content_size)
                } if content_disposition else {"Content-Length": str(content_size)}
            )
            
        except httpx.HTTPError as e:
            logger.error(f"❌ Download error: {e}")
            raise HTTPException(status_code=500, detail="Download failed")


# ============================================
# Get Download URL (Presigned)
# ============================================
@router.get("/{file_id}/download-url")
async def get_download_url(
    file_id: int,
    expires: int = Query(
        3600, 
        ge=60, 
        le=86400, 
        description="URL expiration in seconds (60s - 24h, default: 1 hour)"
    ),
    request: Request = None
):
    """
    Generate presigned MinIO download URL for PDF (temporary direct link)
    
    **Best for:** Large files - client downloads directly from MinIO
    
    - **file_id**: PDF file ID
    - **expires**: URL validity in seconds (default: 1 hour)
    
    Returns temporary download URL that bypasses gateway
    """
    logger.info(f"🔗 Generating download URL for PDF: {file_id} (expires: {expires}s)")
    
    headers = {}
    if request:
        auth_header = request.headers.get("Authorization")
        if auth_header:
            headers["Authorization"] = auth_header
    
    try:
        result, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint=f"/pdf/{file_id}/download-url",
            method="GET",
            headers=headers,
            params={"expires": expires}
        )
        
        if status_code >= 400:
            raise HTTPException(
                status_code=status_code,
                detail=result.get("detail", "Failed to generate download URL")
            )
        
        logger.info(f"✅ Download URL generated for PDF {file_id} (expires in {expires}s)")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error generating URL: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# List All PDFs
# ============================================
@router.get("/")
async def list_files(
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(100, ge=1, le=1000, description="Number of records to return"),
    request: Request = None
):
    """
    List all PDF files with pagination
    
    - **skip**: Offset (default: 0)
    - **limit**: Max results (default: 100, max: 1000)
    """
    logger.info(f"📄 Listing PDF files (skip: {skip}, limit: {limit})")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    params = {"skip": skip, "limit": limit}
    
    try:
        result, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint="/pdf/",
            method="GET",
            headers=headers,
            params=params
        )
        
        if status_code >= 400:
            raise HTTPException(
                status_code=status_code, 
                detail=result.get("detail", "Failed to list files")
            )
        
        count = len(result) if isinstance(result, list) else 0
        logger.info(f"✅ Listed {count} PDF files")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error listing files: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# Delete PDF
# ============================================
@router.delete("/{file_id}")
async def delete_file(file_id: int, request: Request):
    """
    Delete PDF file from MinIO storage and database
    
    ⚠️ Warning: This action cannot be undone!
    """
    logger.info(f"🗑️ Deleting PDF: {file_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    try:
        result, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint=f"/pdf/{file_id}",
            method="DELETE",
            headers=headers
        )
        
        if status_code >= 400:
            raise HTTPException(
                status_code=status_code, 
                detail=result.get("detail", "Delete failed")
            )
        
        logger.info(f"✅ PDF deleted successfully: {file_id} (MinIO + Database + Vectors)")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error deleting file: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# Process/Reprocess PDF
# ============================================
@router.post("/{file_id}/process")
async def process_pdf(
    file_id: int, 
    create_chunks: bool = Query(True, description="Extract and create text chunks"),
    request: Request = None
):
    """
    Process or reprocess PDF file (extract text and create chunks)
    
    Useful for:
    - Reprocessing files that failed initially
    - Creating chunks for files uploaded without chunking
    - Re-extracting with improved extraction methods
    """
    logger.info(f"⚙️ Processing PDF: {file_id} (create_chunks: {create_chunks})")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    try:
        result, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint=f"/pdf/{file_id}/process",
            method="POST",
            headers=headers,
            params={"create_chunks": create_chunks}
        )
        
        if status_code >= 400:
            raise HTTPException(
                status_code=status_code, 
                detail=result.get("detail", "Processing failed")
            )
        
        chunks = result.get('total_chunks', 0)
        logger.info(f"✅ PDF processing completed: {file_id} ({chunks} chunks created)")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error processing PDF: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# Get PDF Metadata
# ============================================
@router.get("/{file_id}/metadata")
async def get_pdf_metadata(file_id: int, request: Request):
    """
    Get PDF metadata (pages, language, extraction method, etc.)
    
    Returns processing info, page count, language detection, quality metrics
    """
    logger.info(f"📊 Getting PDF metadata: {file_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    try:
        result, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint=f"/pdf/{file_id}/metadata",
            method="GET",
            headers=headers
        )
        
        if status_code >= 400:
            raise HTTPException(
                status_code=status_code, 
                detail=result.get("detail", "Metadata not found")
            )
        
        logger.info(f"✅ PDF metadata retrieved: {file_id}")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting metadata: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# Get PDF Chunks
# ============================================
@router.get("/{file_id}/chunks")
async def get_pdf_chunks(
    file_id: int,
    page: int = Query(None, ge=1, description="Filter by specific page number"),
    request: Request = None
):
    """
    Get PDF text chunks (extracted content split into searchable segments)
    
    - **file_id**: PDF file ID
    - **page**: Optional - filter chunks by page number
    
    Returns list of text chunks with metadata
    """
    logger.info(f"📝 Getting PDF chunks: {file_id}" + (f" (page: {page})" if page else ""))
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    params = {}
    if page is not None:
        params["page"] = page
    
    try:
        result, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint=f"/pdf/{file_id}/chunks",
            method="GET",
            headers=headers,
            params=params
        )
        
        if status_code >= 400:
            raise HTTPException(
                status_code=status_code, 
                detail=result.get("detail", "Chunks not found")
            )
        
        chunk_count = len(result) if isinstance(result, list) else 0
        logger.info(f"✅ Retrieved {chunk_count} chunks for PDF {file_id}")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting chunks: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# Get Complete PDF Info
# ============================================
@router.get("/{file_id}/complete")
async def get_pdf_complete(
    file_id: int,
    include_chunks: bool = Query(False, description="Include all text chunks in response"),
    request: Request = None
):
    """
    Get complete PDF information (file + metadata + optionally chunks)
    
    ⚠️ Warning: Response can be very large if include_chunks=true
    
    - **file_id**: PDF file ID
    - **include_chunks**: Include text chunks (default: false)
    """
    logger.info(f"📦 Getting complete PDF info: {file_id} (chunks: {include_chunks})")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    try:
        result, status_code = await service_client.proxy_request(
            service_url=settings.PDF_PROCESSOR_URL,
            endpoint=f"/pdf/{file_id}/complete",
            method="GET",
            headers=headers,
            params={"include_chunks": include_chunks}
        )
        
        if status_code >= 400:
            raise HTTPException(
                status_code=status_code, 
                detail=result.get("detail", "Not found")
            )
        
        logger.info(f"✅ Complete PDF info retrieved: {file_id}")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting complete info: {e}")
        raise HTTPException(status_code=500, detail=str(e))
