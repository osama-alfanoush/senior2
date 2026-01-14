"""
Advanced Audio Service with MinIO Integration - OPTIMIZED VERSION
Handles file operations, preprocessing, MinIO storage, and database integration
Performance optimizations: async I/O, streaming, memory management, connection pooling
"""
import asyncio
import tempfile
import shutil
import numpy as np
import soundfile as sf
import noisereduce as nr
import librosa
from pathlib import Path
from uuid import uuid4
from typing import Tuple, Optional, Dict, Any, AsyncGenerator
from fastapi import UploadFile
import logging
import hashlib
from scipy.signal import wiener
import torch
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import gc
import os
from datetime import datetime, timedelta

from config import settings
from shared.exceptions import AudioProcessingError

from sqlalchemy.orm import Session
from models.file import File
from schemas.file import FileCreate, FileResponse
from repositories.file_repository import FileRepository
from services.minio_client import get_minio_client

try:
    from speechbrain.inference import SpectralMaskEnhancement
    SPEECHBRAIN_AVAILABLE = True
except ImportError:
    SPEECHBRAIN_AVAILABLE = False
    logging.warning("SpeechBrain not available - using basic noise reduction only")

logger = logging.getLogger(__name__)

# Global thread pool for CPU-bound audio processing
_audio_executor: Optional[ThreadPoolExecutor] = None


def get_audio_executor() -> ThreadPoolExecutor:
    """Get or create global thread pool for audio processing"""
    global _audio_executor
    if _audio_executor is None:
        # Use fewer threads to avoid memory issues with large audio files
        _audio_executor = ThreadPoolExecutor(
            max_workers=min(4, os.cpu_count() or 2),
            thread_name_prefix="audio_proc"
        )
    return _audio_executor


# Cache for SpeechBrain enhancer - expensive to load
_speechbrain_enhancer = None
_enhancer_loaded = False


def get_speechbrain_enhancer():
    """Get cached SpeechBrain enhancer (lazy loading)"""
    global _speechbrain_enhancer, _enhancer_loaded
    
    if _enhancer_loaded:
        return _speechbrain_enhancer
    
    if SPEECHBRAIN_AVAILABLE and settings.enable_deep_enhancement:
        try:
            _speechbrain_enhancer = SpectralMaskEnhancement.from_hparams(
                source="speechbrain/metricgan-plus-voicebank"
            )
            logger.info("✅ SpeechBrain enhancement model loaded (cached)")
        except Exception as e:
            logger.warning(f"⚠️ Failed to load SpeechBrain model: {e}")
            _speechbrain_enhancer = None
    
    _enhancer_loaded = True
    return _speechbrain_enhancer


class AdvancedAudioService:
    """Enhanced audio service with PostgreSQL and MinIO integration - OPTIMIZED"""
    
    # Class-level constants for optimization
    CHUNK_SIZE = 1024 * 1024  # 1MB chunks for streaming
    MAX_AUDIO_DURATION = 3600  # 1 hour max
    TEMP_FILE_MAX_AGE_HOURS = 24

    def __init__(self, db: Session):
        self.db = db
        self.repo = FileRepository(db)
        self.minio_client = get_minio_client()  # Uses singleton
        self.base_dir = Path(settings.vad_base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.target_sr = settings.target_sample_rate
        # Use cached enhancer instead of loading per instance
        self.enhancer = get_speechbrain_enhancer()
        self._executor = get_audio_executor()

    def create_file_record(
        self,
        course_id: int,
        filename: str,
        file_size: int,
        minio_path: str,
        uploaded_by: Optional[int] = None
    ) -> FileResponse:
        """Create audio file record in database"""
        file_data = FileCreate(
            course_id=course_id,
            filename=filename,
            file_type='audio',
            file_size=file_size,
            minio_path=minio_path,
            uploaded_by=uploaded_by
        )
        file_obj = File(**file_data.model_dump())
        created_file = self.repo.create(file_obj)
        return FileResponse.model_validate(created_file)

    def get_file(self, file_id: int) -> Optional[File]:
        """Get a single file record by ID"""
        return self.repo.get_by_id(file_id)

    def get_course_audio_files(self, course_id: int) -> list[File]:
        """Get all audio files for a course"""
        return self.repo.get_audio_files(course_id)

    async def save_uploaded_file(self, file: UploadFile, course_id: int) -> Tuple[Path, Path, int]:
        """Save uploaded file to temporary storage for processing - STREAMING VERSION"""
        try:
            session_id = uuid4().hex
            session_dir = self.base_dir / session_id
            session_dir.mkdir(parents=True, exist_ok=True)

            suffix = Path(file.filename or "audio.wav").suffix or ".wav"
            unique_filename = f"{session_id}_uploaded{suffix}"
            file_path = session_dir / unique_filename

            # Stream file to disk instead of loading entirely into memory
            await file.seek(0)
            file_size = 0
            
            with open(file_path, 'wb') as f:
                while chunk := await file.read(self.CHUNK_SIZE):
                    f.write(chunk)
                    file_size += len(chunk)

            logger.info(f"💾 Saved audio to temp: {file_path} ({file_size} bytes)")
            return file_path, session_dir, file_size

        except Exception as e:
            logger.error(f"❌ Failed to save uploaded file: {str(e)}")
            raise AudioProcessingError(f"File save failed: {str(e)}")

    async def upload_to_minio(
        self,
        file_path: Path,
        course_id: int,
        original_filename: str
    ) -> Tuple[bool, str]:
        """Upload processed audio file to MinIO - ASYNC STREAMING VERSION"""
        try:
            # Prepare MinIO path
            bucket_name = f"course-{course_id:03d}"
            object_name = f"audio/{file_path.name}"
            minio_path = f"{bucket_name}/{object_name}"

            # Determine content type
            suffix = file_path.suffix.lower()
            content_type_map = {
                '.wav': 'audio/wav',
                '.mp3': 'audio/mpeg',
                '.flac': 'audio/flac',
                '.ogg': 'audio/ogg',
                '.m4a': 'audio/mp4'
            }
            content_type = content_type_map.get(suffix, 'audio/wav')

            # Stream upload for large files
            file_size = file_path.stat().st_size
            
            # Run blocking I/O in thread pool
            loop = asyncio.get_event_loop()
            success = await loop.run_in_executor(
                self._executor,
                lambda: self._upload_file_sync(
                    bucket_name, object_name, file_path, file_size, content_type
                )
            )

            if success:
                logger.info(f"✅ Uploaded to MinIO: {minio_path}")
                return True, minio_path
            else:
                logger.error(f"❌ MinIO upload failed for {minio_path}")
                return False, ""

        except Exception as e:
            logger.error(f"❌ MinIO upload error: {str(e)}")
            return False, ""

    def _upload_file_sync(
        self, 
        bucket_name: str, 
        object_name: str, 
        file_path: Path,
        file_size: int,
        content_type: str
    ) -> bool:
        """Synchronous file upload with streaming"""
        try:
            self.minio_client.ensure_bucket_exists(bucket_name)
            
            # Use file streaming for upload
            with open(file_path, 'rb') as f:
                self.minio_client.client.put_object(
                    bucket_name=bucket_name,
                    object_name=object_name,
                    data=f,
                    length=file_size,
                    content_type=content_type
                )
            return True
        except Exception as e:
            logger.error(f"Sync upload failed: {e}")
            return False

    def download_from_minio(self, file_id: int) -> Optional[bytes]:
        """Download audio file from MinIO by file ID"""
        try:
            file_record = self.repo.get_by_id(file_id)
            if not file_record:
                logger.error(f"File {file_id} not found in database")
                return None

            minio_path = file_record.minio_path
            parts = minio_path.split('/', 1)
            if len(parts) != 2:
                logger.error(f"Invalid MinIO path format: {minio_path}")
                return None

            bucket_name, object_name = parts
            file_data = self.minio_client.download_file(bucket_name, object_name)
            return file_data

        except Exception as e:
            logger.error(f"❌ Failed to download from MinIO: {e}")
            return None

    async def download_from_minio_streaming(self, file_id: int) -> AsyncGenerator[bytes, None]:
        """Stream download audio file from MinIO - MEMORY EFFICIENT"""
        try:
            file_record = self.repo.get_by_id(file_id)
            if not file_record:
                logger.error(f"File {file_id} not found in database")
                return

            minio_path = file_record.minio_path
            parts = minio_path.split('/', 1)
            if len(parts) != 2:
                logger.error(f"Invalid MinIO path format: {minio_path}")
                return

            bucket_name, object_name = parts
            
            # Stream from MinIO
            response = self.minio_client.client.get_object(bucket_name, object_name)
            try:
                for chunk in response.stream(self.CHUNK_SIZE):
                    yield chunk
            finally:
                response.close()
                response.release_conn()

        except Exception as e:
            logger.error(f"❌ Failed to stream from MinIO: {e}")

    def delete_from_minio(self, file_id: int) -> bool:
        """Delete audio file from MinIO"""
        try:
            file_record = self.repo.get_by_id(file_id)
            if not file_record:
                return False

            minio_path = file_record.minio_path
            parts = minio_path.split('/', 1)

            if len(parts) == 2:
                bucket_name, object_name = parts
                return self.minio_client.delete_file(bucket_name, object_name)

            return False

        except Exception as e:
            logger.error(f"❌ Failed to delete from MinIO: {e}")
            return False

    def get_download_url(self, file_id: int, expires_seconds: int = 3600) -> Optional[str]:
        """Get presigned download URL for audio file"""
        try:
            file_record = self.repo.get_by_id(file_id)
            if not file_record:
                return None

            minio_path = file_record.minio_path
            parts = minio_path.split('/', 1)

            if len(parts) != 2:
                return None

            bucket_name, object_name = parts
            url = self.minio_client.get_file_url(
                bucket_name,
                object_name,
                expires_seconds
            )
            return url

        except Exception as e:
            logger.error(f"❌ Failed to generate download URL: {e}")
            return None

    async def preprocess_audio(self, file_path: Path) -> Tuple[Path, Dict[str, Any]]:
        """Complete audio preprocessing pipeline - OPTIMIZED WITH ASYNC"""
        try:
            logger.info(f"🎵 Starting preprocessing: {file_path}")

            if "preprocessed" in file_path.name:
                logger.warning(f"⚠️ File already preprocessed: {file_path.name}")
                return file_path, {"already_preprocessed": True}

            # Run CPU-intensive audio processing in thread pool
            loop = asyncio.get_event_loop()
            output_path, processing_stats = await loop.run_in_executor(
                self._executor,
                self._preprocess_audio_sync,
                file_path
            )
            
            return output_path, processing_stats

        except Exception as e:
            logger.error(f"❌ Audio preprocessing failed: {str(e)}")
            raise AudioProcessingError(f"Preprocessing failed: {str(e)}")

    def _preprocess_audio_sync(self, file_path: Path) -> Tuple[Path, Dict[str, Any]]:
        """Synchronous audio preprocessing - runs in thread pool"""
        try:
            # Load audio with memory-mapped file for large files
            audio, sr = sf.read(str(file_path), dtype='float32')
            
            # Convert to mono if stereo
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1, dtype=np.float32)

            original_duration = len(audio) / sr
            logger.info(f"📊 Original audio: {original_duration:.2f}s, {sr}Hz")

            # Check duration limit
            if original_duration > self.MAX_AUDIO_DURATION:
                logger.warning(f"⚠️ Audio too long ({original_duration:.0f}s), truncating to {self.MAX_AUDIO_DURATION}s")
                audio = audio[:int(self.MAX_AUDIO_DURATION * sr)]

            # Resample if needed
            if sr != self.target_sr:
                logger.info(f"🔄 Resampling from {sr}Hz to {self.target_sr}Hz")
                audio = librosa.resample(
                    audio, 
                    orig_sr=sr, 
                    target_sr=self.target_sr,
                    res_type='kaiser_fast'  # Faster resampling
                )
                sr = self.target_sr

            processing_stats = {
                "original_duration": original_duration,
                "sample_rate": sr,
                "channels": 1,
                "preprocessing_steps": []
            }

            # Apply processing steps
            if settings.enable_noise_reduction:
                logger.info("🔇 Applying noise reduction...")
                audio = self._apply_noise_reduction(audio, sr)
                processing_stats["preprocessing_steps"].append("noise_reduction")

            if settings.enable_deep_enhancement and self.enhancer:
                logger.info("🤖 Applying deep noise suppression...")
                audio = self._deep_noise_suppression(audio, sr)
                processing_stats["preprocessing_steps"].append("deep_enhancement")

            if settings.enable_dereverberation:
                logger.info("🎚️ Applying dereverberation...")
                audio = self._apply_dereverberation(audio)
                processing_stats["preprocessing_steps"].append("dereverberation")

            if settings.audio_normalization:
                logger.info("📈 Normalizing audio...")
                audio = self._normalize_audio(audio)
                processing_stats["preprocessing_steps"].append("normalization")

            # Write output
            output_path = file_path.parent / f"preprocessed_{file_path.name}"
            sf.write(str(output_path), audio, sr, subtype='PCM_16')

            processing_stats.update({
                "final_duration": len(audio) / sr,
                "output_path": str(output_path),
                "preprocessing_successful": True
            })

            # Explicit cleanup
            del audio
            gc.collect()

            logger.info(f"✅ Preprocessing completed: {output_path}")
            return output_path, processing_stats

        except Exception as e:
            logger.error(f"❌ Sync preprocessing failed: {str(e)}")
            raise AudioProcessingError(f"Preprocessing failed: {str(e)}")

    def _apply_noise_reduction(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply spectral gating noise reduction - OPTIMIZED"""
        try:
            # Use smaller FFT for faster processing
            n_fft = min(2048, len(audio) // 4)
            hop_length = n_fft // 4
            
            audio_denoised = nr.reduce_noise(
                y=audio,
                sr=sr,
                stationary=False,
                prop_decrease=settings.noise_reduction_strength,
                n_fft=n_fft,
                win_length=n_fft,
                hop_length=hop_length,
                n_jobs=1  # Single thread for predictable memory
            )
            logger.debug("✅ Noise reduction applied")
            return audio_denoised.astype(np.float32)
        except Exception as e:
            logger.warning(f"⚠️ Noise reduction failed: {e}")
            return audio

    def _deep_noise_suppression(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply deep learning-based noise suppression - OPTIMIZED"""
        if not self.enhancer:
            return audio

        try:
            # Process in chunks for long audio to avoid GPU OOM
            chunk_duration = 30  # seconds
            chunk_samples = chunk_duration * sr
            
            if len(audio) <= chunk_samples:
                audio_tensor = torch.tensor(audio).unsqueeze(0).float()
                with torch.no_grad():
                    enhanced_tensor = self.enhancer.enhance_batch(audio_tensor)
                enhanced_audio = enhanced_tensor.squeeze().cpu().numpy()
            else:
                # Process in chunks
                enhanced_chunks = []
                for i in range(0, len(audio), chunk_samples):
                    chunk = audio[i:i + chunk_samples]
                    chunk_tensor = torch.tensor(chunk).unsqueeze(0).float()
                    with torch.no_grad():
                        enhanced_chunk = self.enhancer.enhance_batch(chunk_tensor)
                    enhanced_chunks.append(enhanced_chunk.squeeze().cpu().numpy())
                enhanced_audio = np.concatenate(enhanced_chunks)
            
            logger.debug("✅ Deep noise suppression applied")
            return enhanced_audio.astype(np.float32)
        except Exception as e:
            logger.warning(f"⚠️ Deep enhancement failed: {e}")
            return audio

    def _apply_dereverberation(self, audio: np.ndarray) -> np.ndarray:
        """Apply dereverberation - OPTIMIZED"""
        try:
            # Use smaller window for faster Wiener filter
            wiener_size = min(5, len(audio) // 100) if len(audio) > 500 else 3
            filtered_audio = wiener(audio, mysize=wiener_size)

            # Smaller FFT for speed
            n_fft = min(1024, len(audio) // 2)
            hop_length = n_fft // 4
            
            stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
            magnitude = np.abs(stft)
            phase = np.angle(stft)

            alpha = 0.1
            enhanced_magnitude = magnitude - alpha * np.mean(magnitude, axis=1, keepdims=True)
            enhanced_magnitude = np.maximum(enhanced_magnitude, 0.1 * magnitude)

            enhanced_stft = enhanced_magnitude * np.exp(1j * phase)
            enhanced_audio = librosa.istft(enhanced_stft, hop_length=hop_length, length=len(audio))

            final_audio = (0.7 * filtered_audio + 0.3 * enhanced_audio).astype(np.float32)
            logger.debug("✅ Dereverberation applied")
            return final_audio

        except Exception as e:
            logger.warning(f"⚠️ Dereverberation failed: {e}")
            return audio

    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio amplitude - VECTORIZED"""
        try:
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                normalized = audio / max_val * 0.8
            else:
                return audio

            rms = np.sqrt(np.mean(normalized ** 2))
            target_rms = 0.15
            if rms > 0:
                scale = target_rms / rms
                rms_normalized = normalized * scale
                # Vectorized clipping check
                final_normalized = np.where(
                    np.abs(rms_normalized) > 0.95,
                    normalized,
                    rms_normalized
                )
            else:
                final_normalized = normalized

            logger.debug("✅ Audio normalization applied")
            return final_normalized.astype(np.float32)

        except Exception as e:
            logger.warning(f"⚠️ Normalization failed: {e}")
            return audio

    def calculate_file_hash(self, content: bytes) -> str:
        """Calculate SHA-256 hash"""
        return hashlib.sha256(content).hexdigest()

    async def cleanup_session(self, session_dir: Path) -> None:
        """Clean up temporary session directory"""
        try:
            if session_dir.exists():
                # Run in thread to not block
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(
                    self._executor,
                    lambda: shutil.rmtree(session_dir, ignore_errors=True)
                )
                logger.info(f"🧹 Cleaned up temp: {session_dir}")
        except Exception as e:
            logger.error(f"❌ Cleanup failed: {str(e)}")
            # Don't raise - cleanup failure shouldn't break the flow

    async def cleanup_old_temp_files(self) -> int:
        """Clean up temporary files older than MAX_AGE - BACKGROUND TASK"""
        try:
            cleaned_count = 0
            cutoff_time = datetime.now() - timedelta(hours=self.TEMP_FILE_MAX_AGE_HOURS)
            
            for item in self.base_dir.iterdir():
                if item.is_dir():
                    # Check modification time
                    mtime = datetime.fromtimestamp(item.stat().st_mtime)
                    if mtime < cutoff_time:
                        shutil.rmtree(item, ignore_errors=True)
                        cleaned_count += 1
                        logger.debug(f"🧹 Cleaned old temp dir: {item}")
            
            if cleaned_count > 0:
                logger.info(f"🧹 Cleaned {cleaned_count} old temp directories")
            
            return cleaned_count
            
        except Exception as e:
            logger.error(f"❌ Old temp cleanup failed: {e}")
            return 0


# Cleanup executor on module unload
def _cleanup_executor():
    global _audio_executor
    if _audio_executor:
        _audio_executor.shutdown(wait=False)
        _audio_executor = None


import atexit
atexit.register(_cleanup_executor)
