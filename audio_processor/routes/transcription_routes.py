"""
Transcription Routes - Whisper transcription with course integration
RBAC Protected:
- Transcribe: Professor/Admin only
- View: All authenticated users
- Delete: Professor/Admin only
"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from database.session import get_db
from services.transcription_service import AdvancedTranscriptionService
from schemas.transcription import TranscriptionResponse, TranscriptionWithChunks
from models.file import File
from models.transcription import Transcription
from auth.dependencies import get_current_user, require_professor, TokenData
from minio import Minio
from config import settings
import os
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/transcription", tags=["Transcription"])

# MinIO client (reuse across requests)
minio_client = Minio(
    settings.MINIO_ENDPOINT,
    access_key=settings.MINIO_ACCESS_KEY,
    secret_key=settings.MINIO_SECRET_KEY,
    secure=False,
)


@router.post("/{file_id}/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    file_id: int,
    language: str = Query("ar", description="Language code (ar, en, etc.)"),
    create_chunks: bool = Query(True, description="Create transcription chunks for RAG"),
    current_user: TokenData = Depends(require_professor),
    db: Session = Depends(get_db),
):
    """
    Transcribe an audio file by file_id
    
    **Requires: Professor or Admin role**

    - **file_id**: Audio file ID to transcribe
    - **language**: Language code (default: ar for Arabic)
    - **create_chunks**: Whether to create chunks for RAG (default: True)
    """
    service = AdvancedTranscriptionService(db)

    # 1) Get file record from database
    file_record = db.query(File).filter(
        File.id == file_id,
        File.file_type == "audio",
    ).first()

    if not file_record:
        raise HTTPException(
            status_code=404,
            detail=f"Audio file with id {file_id} not found",
        )

    if not getattr(file_record, "minio_path", None):
        raise HTTPException(
            status_code=400,
            detail=f"Audio file {file_id} has no MinIO path",
        )

    # 2) Resolve MinIO bucket/object from minio_path
    try:
        bucket_name, object_name = file_record.minio_path.split("/", 1)
    except ValueError:
        logger.error(f"Invalid minio_path format for file {file_id}: {file_record.minio_path}")
        raise HTTPException(
            status_code=500,
            detail="Invalid MinIO path format for audio file",
        )

    # 3) Download to a unique local file for THIS file_id
    os.makedirs("tmp/audio", exist_ok=True)
    local_path = f"tmp/audio/{file_id}_preprocessed.wav"

    try:
        logger.info(
            f"⬇️ Downloading audio for transcription by user {current_user.user_id}: "
            f"file_id={file_id}, bucket={bucket_name}, object={object_name}"
        )
        minio_client.fget_object(bucket_name, object_name, local_path)
    except Exception as e:
        logger.error(f"Failed to download audio from MinIO for file {file_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to download audio from storage",
        )

    if not os.path.exists(local_path):
        raise HTTPException(
            status_code=404,
            detail="Downloaded audio file not found on disk",
        )

    # 4) Perform transcription on the correct file
    try:
        text, timestamped, segments, metadata = await service.transcribe_file(
            audio_path=local_path,
            audio_file_id=file_id,
            course_id=file_record.course_id,
            language=language,
            task="transcribe",
            include_timestamps=True,
            create_chunks=create_chunks,
        )

        # Get the transcription that was just created
        transcription = db.query(Transcription).filter(
            Transcription.audio_file_id == file_id
        ).order_by(Transcription.id.desc()).first()

        if not transcription:
            raise HTTPException(
                status_code=500,
                detail="Transcription was created but could not be retrieved",
            )

        logger.info(f"✅ Transcription completed: transcription_id={transcription.id}, file_id={file_id}")
        return transcription

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Transcription failed for file {file_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


@router.get("/{transcription_id}", response_model=TranscriptionWithChunks)
def get_transcription(
    transcription_id: int,
    include_chunks: bool = Query(True, description="Include transcription chunks"),
    current_user: TokenData = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Get transcription by ID with optional chunks
    
    **Requires: Any authenticated user**

    - **transcription_id**: Transcription ID to retrieve
    - **include_chunks**: Include transcription chunks (default: True)
    """
    transcription = db.query(Transcription).filter(
        Transcription.id == transcription_id
    ).first()

    if not transcription:
        raise HTTPException(
            status_code=404,
            detail=f"Transcription {transcription_id} not found",
        )

    return transcription


@router.get("/file/{file_id}", response_model=TranscriptionResponse)
def get_transcription_by_file(
    file_id: int,
    current_user: TokenData = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Get transcription by audio file ID
    
    **Requires: Any authenticated user**

    - **file_id**: Audio file ID
    """
    transcription = db.query(Transcription).filter(
        Transcription.audio_file_id == file_id
    ).first()

    if not transcription:
        raise HTTPException(
            status_code=404,
            detail=f"No transcription found for file {file_id}",
        )

    return transcription


@router.get("/course/{course_id}", response_model=list[TranscriptionResponse])
def get_course_transcriptions(
    course_id: int,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    current_user: TokenData = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Get all transcriptions for a course
    
    **Requires: Any authenticated user**

    - **course_id**: Course ID
    - **skip**: Number of records to skip (pagination)
    - **limit**: Maximum number of records to return
    """
    transcriptions = db.query(Transcription).filter(
        Transcription.course_id == course_id
    ).offset(skip).limit(limit).all()

    return transcriptions


@router.delete("/{transcription_id}")
def delete_transcription(
    transcription_id: int,
    current_user: TokenData = Depends(require_professor),
    db: Session = Depends(get_db),
):
    """
    Delete transcription and its chunks
    
    **Requires: Professor or Admin role**

    - **transcription_id**: Transcription ID to delete
    """
    transcription = db.query(Transcription).filter(
        Transcription.id == transcription_id
    ).first()

    if not transcription:
        raise HTTPException(
            status_code=404,
            detail=f"Transcription {transcription_id} not found",
        )

    db.delete(transcription)
    db.commit()

    return {"message": f"Transcription {transcription_id} deleted successfully"}
