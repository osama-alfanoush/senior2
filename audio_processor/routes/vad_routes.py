"""
VAD Routes - Voice Activity Detection with course integration
RBAC Protected:
- Process VAD: Professor/Admin only
- View: All authenticated users
"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from database.session import get_db
from services.vad_service import IntelligentVADService
from schemas.vad_result import VadResultResponse
from models.file import File
from auth.dependencies import get_current_user, require_professor, TokenData
import os
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/vad", tags=["Voice Activity Detection"])


@router.post("/{file_id}/vad", response_model=VadResultResponse)
def run_vad_on_file(
    file_id: int,
    out_dir: str = Query("./tmp/vad", description="Output directory for VAD segments"),
    current_user: TokenData = Depends(require_professor),
    db: Session = Depends(get_db)
):
    """
    Run Voice Activity Detection on audio file
    
    **Requires: Professor or Admin role**
    
    - **file_id**: Audio file ID to process
    - **out_dir**: Output directory for VAD segments
    """
    service = IntelligentVADService(db)
    
    # Get file record
    file_record = db.query(File).filter(
        File.id == file_id,
        File.file_type == 'audio'
    ).first()
    
    if not file_record:
        raise HTTPException(
            status_code=404,
            detail=f"Audio file {file_id} not found"
        )
    
    # Find audio file path
    base_path = "tmp/audio"
    audio_path = None
    
    if os.path.exists(base_path):
        for root, dirs, files in os.walk(base_path):
            for filename in files:
                if "preprocessed" in filename:
                    audio_path = os.path.join(root, filename)
                    break
            if audio_path:
                break
    
    if not audio_path or not os.path.exists(audio_path):
        raise HTTPException(
            status_code=404,
            detail=f"Audio file path not found. Please upload audio first."
        )
    
    try:
        logger.info(f"🎙️ Running VAD by user {current_user.user_id} on file {file_id}")
        
        # Run VAD
        result = service.run_intelligent_vad(
            audio_path,
            out_dir,
            file_id
        )
        
        # Get the VAD result from database
        vad_result = service.repo.get_by_audio_id(file_id)
        
        if not vad_result:
            raise HTTPException(
                status_code=500,
                detail="VAD completed but result not found in database"
            )
        
        logger.info(f"✅ VAD completed for file {file_id}: {result['total_segments']} segments")
        return vad_result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ VAD failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"VAD failed: {str(e)}")


@router.get("/{vad_result_id}", response_model=VadResultResponse)
def get_vad_result(
    vad_result_id: int,
    current_user: TokenData = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get VAD result by ID
    
    **Requires: Any authenticated user**
    
    - **vad_result_id**: VAD result ID
    """
    service = IntelligentVADService(db)
    vad_result = service.repo.get_by_id(vad_result_id)
    
    if not vad_result:
        raise HTTPException(
            status_code=404,
            detail=f"VAD result {vad_result_id} not found"
        )
    
    return vad_result


@router.get("/file/{file_id}", response_model=VadResultResponse)
def get_vad_by_file(
    file_id: int,
    current_user: TokenData = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get VAD result by audio file ID
    
    **Requires: Any authenticated user**
    
    - **file_id**: Audio file ID
    """
    service = IntelligentVADService(db)
    vad_result = service.repo.get_by_audio_id(file_id)
    
    if not vad_result:
        raise HTTPException(
            status_code=404,
            detail=f"No VAD result found for file {file_id}"
        )
    
    return vad_result


@router.get("/stats/performance")
def get_vad_performance_stats(
    current_user: TokenData = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get VAD service performance statistics
    
    **Requires: Any authenticated user**
    """
    service = IntelligentVADService(db)
    return service.get_performance_stats()
