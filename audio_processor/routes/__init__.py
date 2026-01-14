from fastapi import APIRouter

from routes.audio_routes import router as audio_router
from routes.transcription_routes import router as transcription_router
from routes.vad_routes import router as vad_router


router = APIRouter()
router.include_router(audio_router, prefix="/audio", tags=["audio"])
router.include_router(transcription_router, prefix="/transcription", tags=["transcription"])
router.include_router(vad_router, prefix="/vad", tags=["vad"])
