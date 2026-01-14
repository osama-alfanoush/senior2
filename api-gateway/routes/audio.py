"""
Audio processing routes
Proxy all requests to Audio Processor Service
NOW WITH MinIO DOWNLOAD SUPPORT
"""
from fastapi import APIRouter, UploadFile, File, Request, HTTPException, Query
from fastapi.responses import StreamingResponse
from services.service_client import service_client
from config import settings
import logging

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post("/upload")
async def upload_audio(
    course_id: int = Query(..., description="Course ID"),
    file: UploadFile = File(...),
    request: Request = None
):
    """Upload audio file for transcription and MinIO storage"""
    logger.info(f"🎙️ Uploading audio: {file.filename} for course: {course_id}")
    
    file_content = await file.read()
    files = {"file": (file.filename, file_content, file.content_type)}
    data = {"course_id": str(course_id)}
    
    headers = {}
    if request:
        auth_header = request.headers.get("Authorization")
        if auth_header:
            headers["Authorization"] = auth_header
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUDIO_PROCESSOR_URL,
        endpoint="/audio/upload",
        method="POST",
        files=files,
        data=data,
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Upload failed"))
    
    logger.info(f"✅ Audio uploaded: {file.filename} → MinIO: {result.get('minio_path', 'N/A')}")
    return result

@router.get("/course/{course_id}")
async def get_course_audio(course_id: int, request: Request):
    """Get all audio files for a specific course"""
    logger.info(f"📂 Getting audio files for course: {course_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUDIO_PROCESSOR_URL,
        endpoint=f"/audio/course/{course_id}",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Not found"))
    
    logger.info(f"✅ Retrieved {len(result) if isinstance(result, list) else 0} audio files for course {course_id}")
    return result

@router.get("/{audio_id}")
async def get_audio(audio_id: int, request: Request):
    """Get audio file details"""
    logger.info(f"📝 Getting audio: {audio_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUDIO_PROCESSOR_URL,
        endpoint=f"/audio/{audio_id}",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Not found"))
    
    logger.info(f"✅ Audio retrieved: {audio_id}")
    return result

# 🆕 NEW: Download audio file from MinIO
@router.get("/{audio_id}/download")
async def download_audio(audio_id: int, request: Request):
    """
    Download audio file from MinIO storage
    Streams the actual audio file content
    """
    logger.info(f"⬇️ Downloading audio: {audio_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    # Use httpx directly for streaming binary content
    import httpx
    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            response = await client.get(
                f"{settings.AUDIO_PROCESSOR_URL}/audio/{audio_id}/download",
                headers=headers
            )
            
            if response.status_code >= 400:
                raise HTTPException(
                    status_code=response.status_code,
                    detail="Download failed"
                )
            
            # Get content type and filename from response headers
            content_type = response.headers.get("content-type", "audio/wav")
            content_disposition = response.headers.get("content-disposition", "")
            
            logger.info(f"✅ Audio downloaded: {audio_id} ({len(response.content)} bytes)")
            
            return StreamingResponse(
                iter([response.content]),
                media_type=content_type,
                headers={"Content-Disposition": content_disposition} if content_disposition else {}
            )
            
        except httpx.HTTPError as e:
            logger.error(f"❌ Download failed for audio {audio_id}: {e}")
            raise HTTPException(status_code=500, detail="Download failed")

# 🆕 NEW: Get presigned MinIO download URL
@router.get("/{audio_id}/download-url")
async def get_download_url(
    audio_id: int,
    expires: int = Query(3600, description="URL expiration in seconds (default: 1 hour)"),
    request: Request = None
):
    """
    Get presigned MinIO download URL (temporary direct link)
    Recommended for large files - client downloads directly from MinIO
    """
    logger.info(f"🔗 Generating download URL for audio: {audio_id} (expires: {expires}s)")
    
    headers = {}
    if request:
        auth_header = request.headers.get("Authorization")
        if auth_header:
            headers["Authorization"] = auth_header
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUDIO_PROCESSOR_URL,
        endpoint=f"/audio/{audio_id}/download-url",
        method="GET",
        headers=headers,
        params={"expires": expires}
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Failed to generate download URL")
        )
    
    logger.info(f"✅ Download URL generated for audio {audio_id}")
    return result

@router.get("/")
async def list_audio(request: Request):
    """List all audio files"""
    logger.info("🎙️ Listing audio files")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    params = dict(request.query_params)
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUDIO_PROCESSOR_URL,
        endpoint="/audio/",
        method="GET",
        headers=headers,
        params=params
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "List failed"))
    
    return result

@router.delete("/{audio_id}")
async def delete_audio(audio_id: int, request: Request):
    """Delete audio file from MinIO and database"""
    logger.info(f"🗑️ Deleting audio: {audio_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUDIO_PROCESSOR_URL,
        endpoint=f"/audio/{audio_id}",
        method="DELETE",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Delete failed"))
    
    logger.info(f"✅ Audio deleted: {audio_id} (MinIO + Database)")
    return result

@router.post("/{audio_id}/transcribe")
async def transcribe_audio(audio_id: int, request: Request):
    """
    Start transcription for audio file
    Uses extended timeout (1 hour) for long audio files
    """
    logger.info(f"🎙️ Starting transcription: {audio_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    # Use extended timeout for transcription (3600 seconds = 1 hour)
    import httpx
    async with httpx.AsyncClient(timeout=3600.0) as client:
        try:
            response = await client.post(
                f"{settings.AUDIO_PROCESSOR_URL}/transcription/{audio_id}/transcribe",
                headers=headers
            )
            
            if response.status_code >= 400:
                try:
                    error_detail = response.json().get("detail", "Transcription failed")
                except:
                    error_detail = "Transcription failed"
                raise HTTPException(status_code=response.status_code, detail=error_detail)
            
            result = response.json()
            logger.info(f"✅ Transcription completed: {audio_id}")
            return result
            
        except httpx.TimeoutException:
            logger.error(f"❌ Transcription timeout for audio {audio_id}")
            raise HTTPException(status_code=504, detail="Transcription timed out after 1 hour")
        except httpx.HTTPError as e:
            logger.error(f"❌ Transcription failed for audio {audio_id}: {e}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

@router.get("/transcription/{transcription_id}")
async def get_transcription(transcription_id: int, request: Request):
    """Get transcription details"""
    logger.info(f"📝 Getting transcription: {transcription_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUDIO_PROCESSOR_URL,
        endpoint=f"/transcription/{transcription_id}",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Not found"))
    
    logger.info(f"✅ Transcription retrieved: {transcription_id}")
    return result


@router.get("/{audio_id}/transcription")
async def get_transcription_by_file(audio_id: int, request: Request):
    """Get transcription for a specific audio file"""
    logger.info(f"📝 Getting transcription for audio file: {audio_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUDIO_PROCESSOR_URL,
        endpoint=f"/transcription/file/{audio_id}",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Not found"))
    
    logger.info(f"✅ Transcription retrieved for audio file: {audio_id}")
    return result

@router.post("/{audio_id}/vad")
async def run_vad(audio_id: int, request: Request):
    """Run Voice Activity Detection on audio"""
    logger.info(f"🎙️ Running VAD: {audio_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUDIO_PROCESSOR_URL,
        endpoint=f"/vad/{audio_id}/vad",
        method="POST",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "VAD failed"))
    
    logger.info(f"✅ VAD completed: {audio_id}")
    return result

@router.get("/vad/{vad_result_id}")
async def get_vad_result(vad_result_id: int, request: Request):
    """Get VAD result details"""
    logger.info(f"📊 Getting VAD result: {vad_result_id}")
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUDIO_PROCESSOR_URL,
        endpoint=f"/vad/{vad_result_id}",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Not found"))
    
    logger.info(f"✅ VAD result retrieved: {vad_result_id}")
    return result
