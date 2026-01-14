"""
Audio Routes - File upload, download, and management with MinIO integration
RBAC Protected:
- Upload: Professor/Admin only
- View/List: All authenticated users
- Download: All authenticated users
- Delete: Professor/Admin only
"""
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Form, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from database.session import get_db
from services.audio_service import AdvancedAudioService
from schemas.file import FileResponse
from auth.dependencies import get_current_user, require_professor, TokenData
from typing import Optional
import logging
import io

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/audio", tags=["Audio Processing"])


@router.post("/upload", response_model=FileResponse)
async def upload_audio(
    file: UploadFile = File(...),
    course_id: int = Form(...),
    current_user: TokenData = Depends(require_professor),
    db: Session = Depends(get_db)
):
    """
    Upload and preprocess audio file, then store in MinIO
    
    **Requires: Professor or Admin role**
    
    - **file**: Audio file (WAV, MP3, etc.)
    - **course_id**: Course ID this audio belongs to
    """
    service = AdvancedAudioService(db)
    
    try:
        uploaded_by = int(current_user.user_id)
        
        # Step 1: Save to temporary storage
        file_path, session_dir, file_size = await service.save_uploaded_file(file, course_id)
        
        # Step 2: Preprocess audio
        preprocessed_path, stats = await service.preprocess_audio(file_path)
        
        # Step 3: Upload to MinIO
        logger.info(f"📤 Uploading to MinIO by user {uploaded_by}...")
        upload_success, minio_path = await service.upload_to_minio(
            preprocessed_path,
            course_id,
            file.filename or "audio.wav"
        )
        
        if not upload_success:
            raise HTTPException(status_code=500, detail="Failed to upload to MinIO")
        
        # Step 4: Create database record
        created_file = service.create_file_record(
            course_id=course_id,
            filename=file.filename or preprocessed_path.name,
            file_size=file_size,
            minio_path=minio_path,
            uploaded_by=uploaded_by
        )
        
        # Step 5: Cleanup temporary files
        await service.cleanup_session(session_dir)
        
        logger.info(f"✅ Audio uploaded successfully: ID {created_file.id}, MinIO: {minio_path}")
        return created_file
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Audio upload failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.get("/course/{course_id}", response_model=list[FileResponse])
def get_course_audio_files(
    course_id: int,
    current_user: TokenData = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get all audio files for a specific course
    
    **Requires: Any authenticated user**
    
    - **course_id**: Course ID to fetch audio files from
    """
    service = AdvancedAudioService(db)
    audio_files = service.get_course_audio_files(course_id)
    
    if not audio_files:
        return []
    
    return audio_files


@router.get("/{file_id}", response_model=FileResponse)
def get_audio_file(
    file_id: int,
    current_user: TokenData = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get specific audio file by ID
    
    **Requires: Any authenticated user**
    
    - **file_id**: File ID to retrieve
    """
    service = AdvancedAudioService(db)
    audio_file = service.get_file(file_id)
    
    if not audio_file:
        raise HTTPException(status_code=404, detail=f"Audio file {file_id} not found")
    
    if audio_file.file_type != 'audio':
        raise HTTPException(status_code=400, detail="File is not an audio file")
    
    return audio_file


@router.get("/{file_id}/download")
def download_audio(
    file_id: int,
    current_user: TokenData = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Download audio file from MinIO
    
    **Requires: Any authenticated user**
    
    - **file_id**: File ID to download
    
    Returns the actual audio file for download
    """
    service = AdvancedAudioService(db)
    
    # Get file record
    file_record = service.get_file(file_id)
    if not file_record:
        raise HTTPException(status_code=404, detail=f"File {file_id} not found")
    
    if file_record.file_type != 'audio':
        raise HTTPException(status_code=400, detail="File is not an audio file")
    
    # Download from MinIO
    file_data = service.download_from_minio(file_id)
    
    if not file_data:
        raise HTTPException(status_code=500, detail="Failed to download file from MinIO")
    
    # Determine content type from filename
    filename = file_record.filename
    content_type_map = {
        '.wav': 'audio/wav',
        '.mp3': 'audio/mpeg',
        '.flac': 'audio/flac',
        '.ogg': 'audio/ogg',
        '.m4a': 'audio/mp4'
    }
    
    import os
    ext = os.path.splitext(filename)[1].lower()
    content_type = content_type_map.get(ext, 'audio/wav')
    
    # Return as streaming response
    return StreamingResponse(
        io.BytesIO(file_data),
        media_type=content_type,
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@router.get("/{file_id}/download-url")
def get_download_url(
    file_id: int,
    expires: int = Query(3600, description="URL expiration in seconds"),
    current_user: TokenData = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get presigned download URL for audio file (temporary link)
    
    **Requires: Any authenticated user**
    
    - **file_id**: File ID
    - **expires**: URL expiration time in seconds (default: 3600 = 1 hour)
    
    Returns a temporary MinIO URL that expires after the specified time
    """
    service = AdvancedAudioService(db)
    
    # Check if file exists
    file_record = service.get_file(file_id)
    if not file_record:
        raise HTTPException(status_code=404, detail=f"File {file_id} not found")
    
    if file_record.file_type != 'audio':
        raise HTTPException(status_code=400, detail="File is not an audio file")
    
    # Generate presigned URL
    url = service.get_download_url(file_id, expires_seconds=expires)
    
    if not url:
        raise HTTPException(
            status_code=404,
            detail=f"Failed to generate download URL for file {file_id}"
        )
    
    return {
        "file_id": file_id,
        "filename": file_record.filename,
        "download_url": url,
        "expires_in_seconds": expires
    }


@router.delete("/{file_id}")
def delete_audio_file(
    file_id: int,
    current_user: TokenData = Depends(require_professor),
    db: Session = Depends(get_db)
):
    """
    Delete audio file from MinIO and database
    
    **Requires: Professor or Admin role**
    
    - **file_id**: File ID to delete
    
    Deletes:
    - Audio file from MinIO storage
    - File record from database
    - Associated transcriptions and VAD results
    """
    service = AdvancedAudioService(db)
    audio_file = service.get_file(file_id)
    
    if not audio_file:
        raise HTTPException(status_code=404, detail=f"Audio file {file_id} not found")
    
    if audio_file.file_type != 'audio':
        raise HTTPException(status_code=400, detail="File is not an audio file")
    
    # Delete from MinIO
    minio_deleted = service.delete_from_minio(file_id)
    if not minio_deleted:
        logger.warning(f"⚠️ Failed to delete file {file_id} from MinIO")
    
    # Delete from database
    service.repo.delete(audio_file)
    
    return {
        "message": f"Audio file {file_id} deleted successfully",
        "deleted_from_minio": minio_deleted,
        "deleted_from_database": True
    }
