"""
Advanced Transcription Service - OPTIMIZED VERSION
Integrates Whisper with PostgreSQL for robust transcription management
Performance optimizations: model caching, batch chunk creation, smart chunking
"""
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import time
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
from sqlalchemy.orm import Session
import numpy as np

from models.transcription import Transcription, TranscriptionChunk
from schemas.transcription import TranscriptionCreate, TranscriptionChunkCreate
from repositories.transcription_repository import TranscriptionRepository, TranscriptionChunkRepository

from faster_whisper import WhisperModel
from config import settings

logger = logging.getLogger(__name__)


class TranscriptionSegment:
    """Helper class for segment data"""
    __slots__ = ['start_time', 'end_time', 'text', 'confidence']
    
    def __init__(self, start_time: float, end_time: float, text: str, confidence: Optional[float] = None):
        self.start_time = start_time
        self.end_time = end_time
        self.text = text
        self.confidence = confidence


# Global Whisper model cache - expensive to load
_whisper_model: Optional[WhisperModel] = None
_whisper_model_name: Optional[str] = None
_model_load_time: float = 0.0


def get_whisper_model() -> Tuple[WhisperModel, Dict]:
    """Get cached Whisper model (singleton pattern)"""
    global _whisper_model, _whisper_model_name, _model_load_time
    
    # Return cached model if same configuration
    if _whisper_model is not None and _whisper_model_name == settings.WHISPER_MODEL:
        return _whisper_model, {
            "model_name": _whisper_model_name,
            "device": settings.DEVICE,
            "compute_type": settings.COMPUTE_TYPE,
            "is_loaded": True,
            "load_time": _model_load_time,
            "cached": True
        }
    
    # Load model
    start_time = time.time()
    logger.info(f"🤖 Loading Whisper model: {settings.WHISPER_MODEL}")
    logger.info(f"📍 Device: {settings.DEVICE}, Compute: {settings.COMPUTE_TYPE}")
    
    try:
        _whisper_model = WhisperModel(
            settings.WHISPER_MODEL,
            device=settings.DEVICE,
            compute_type=settings.COMPUTE_TYPE,
            cpu_threads=4 if settings.DEVICE == "cpu" else 0,
            num_workers=2,  # Increased for better throughput
            download_root=None,
            local_files_only=False
        )
        
        _model_load_time = time.time() - start_time
        _whisper_model_name = settings.WHISPER_MODEL
        
        logger.info(f"✅ Whisper model loaded successfully in {_model_load_time:.2f}s")
        
        return _whisper_model, {
            "model_name": _whisper_model_name,
            "device": settings.DEVICE,
            "compute_type": settings.COMPUTE_TYPE,
            "is_loaded": True,
            "load_time": _model_load_time,
            "cached": False
        }
        
    except Exception as e:
        logger.error(f"❌ Failed to load Whisper model: {e}")
        raise Exception(f"Model loading failed: {str(e)}")


class AdvancedTranscriptionService:
    """Advanced Whisper transcription service with timestamp support and database operations - OPTIMIZED"""
    
    # Smart chunking configuration
    MIN_CHUNK_DURATION = 2.0  # Minimum seconds per chunk
    MAX_CHUNK_DURATION = 30.0  # Maximum seconds per chunk
    TARGET_CHUNK_WORDS = 50  # Target words per chunk for RAG
    BATCH_SIZE = 100  # Chunks per batch insert

    def __init__(self, db: Session):
        self.db = db
        self.repo = TranscriptionRepository(db)
        self.chunk_repo = TranscriptionChunkRepository(db)
        
        # Use global cached model
        self._model, self._model_info = get_whisper_model()
        
        self._performance_stats = {
            "total_transcriptions": 0,
            "total_processing_time": 0.0,
            "avg_processing_speed": 0.0,
            "model_load_time": self._model_info.get("load_time", 0.0)
        }
        
        # Shared executor
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="whisper")

    def _get_supported_languages(self) -> List[str]:
        """Get supported languages"""
        return [
            "ar", "en", "fr", "es", "de", "it", "pt", "ru", "zh", "ja",
            "ko", "hi", "tr", "pl", "nl", "sv", "da", "no", "fi", "he",
            "cs", "sk", "hu", "ro", "bg", "hr", "sl", "et", "lv", "lt"
        ]

    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds to MM:SS format"""
        total_seconds = int(seconds)
        minutes = total_seconds // 60
        secs = total_seconds % 60
        return f"{minutes:02d}:{secs:02d}"

    def _create_timestamped_text(self, segments: List[TranscriptionSegment]) -> str:
        """Create timestamped text from segments"""
        timestamped_lines = []
        for segment in segments:
            start_time = self._format_timestamp(segment.start_time)
            end_time = self._format_timestamp(segment.end_time)
            text = segment.text.strip()
            if text:
                timestamped_line = f"{start_time}-{end_time}: {text}"
                timestamped_lines.append(timestamped_line)
        return "\n".join(timestamped_lines)

    async def transcribe_file(
        self,
        audio_path: str,
        audio_file_id: int,
        course_id: int,
        language: str = "ar",
        task: str = "transcribe",
        initial_prompt: Optional[str] = None,
        temperature: float = 0.0,
        condition_on_previous_text: bool = False,
        word_timestamps: bool = True,
        vad_filter: bool = False,
        include_timestamps: bool = True,
        create_chunks: bool = True,
        smart_chunking: bool = True  # NEW: Enable smart chunking for better RAG
    ) -> Tuple[str, str, List[TranscriptionSegment], Dict]:
        """Transcribe audio file with optional timestamped text and PostgreSQL storage - OPTIMIZED"""
        if not self._model:
            raise Exception("Whisper model not loaded")

        audio_path_obj = Path(audio_path)
        if not audio_path_obj.exists():
            raise Exception(f"Audio file not found: {audio_path}")

        start_time = time.time()
        try:
            logger.info(f"🎙️ Transcribing: {audio_path_obj.name}")
            
            # Optimized transcription parameters
            transcribe_params = {
                "language": language if language != "auto" else None,
                "task": task,
                "beam_size": 5,
                "best_of": 1,
                "patience": 1.0,
                "length_penalty": 1.0,
                "repetition_penalty": 1.0,
                "no_repeat_ngram_size": 0,
                "temperature": temperature,
                "compression_ratio_threshold": 2.4,
                "log_prob_threshold": -1.0,
                "no_speech_threshold": 0.6,
                "condition_on_previous_text": condition_on_previous_text,
                "initial_prompt": initial_prompt,
                "prefix": None,
                "suppress_blank": True,
                "suppress_tokens": [-1],
                "without_timestamps": False,
                "max_initial_timestamp": 1.0,
                "word_timestamps": word_timestamps,
                "prepend_punctuations": "\"'([{-",
                "append_punctuations": "\"'.,:!?)]}"
            }

            if vad_filter:
                transcribe_params["vad_filter"] = True
                transcribe_params["vad_parameters"] = {
                    "threshold": 0.5,
                    "min_speech_duration_ms": 250,
                    "max_speech_duration_s": 30,
                    "min_silence_duration_ms": 2000,
                    "window_size_samples": 1024,
                    "speech_pad_ms": 400
                }

            # Run transcription in executor
            loop = asyncio.get_event_loop()
            segments, info = await loop.run_in_executor(
                self._executor,
                lambda: self._model.transcribe(str(audio_path), **transcribe_params)
            )

            # Process segments efficiently
            text_parts = []
            segment_entities = []
            
            for segment in segments:
                if hasattr(segment, 'text') and segment.text.strip():
                    text_parts.append(segment.text.strip())
                    segment_entity = TranscriptionSegment(
                        start_time=segment.start,
                        end_time=segment.end,
                        text=segment.text.strip(),
                        confidence=getattr(segment, 'avg_logprob', None)
                    )
                    segment_entities.append(segment_entity)

            full_text = " ".join(text_parts).strip()
            timestamped_text = self._create_timestamped_text(segment_entities) if include_timestamps else ""
            audio_duration = getattr(info, 'duration', 0)

            # Create transcription record
            transcription_data = TranscriptionCreate(
                audio_file_id=audio_file_id,
                course_id=course_id,
                transcript_text=full_text,
                language=language,
                duration=int(audio_duration)
            )
            transcription = self.repo.create(Transcription(**transcription_data.model_dump()))

            # Create chunks with smart chunking
            if create_chunks and segment_entities:
                if smart_chunking:
                    self._create_smart_chunks(
                        transcription.id,
                        course_id,
                        segment_entities
                    )
                else:
                    self._create_transcription_chunks(
                        transcription.id,
                        course_id,
                        segment_entities
                    )

            processing_time = time.time() - start_time
            processing_speed = audio_duration / processing_time if processing_time > 0 else 0

            metadata = {
                "processing_time": processing_time,
                "audio_duration": audio_duration,
                "processing_speed": processing_speed,
                "language_detected": getattr(info, 'language', language),
                "language_probability": getattr(info, 'language_probability', 0.0),
                "segments_count": len(segment_entities),
                "characters_count": len(full_text),
                "words_estimated": len(full_text.split()) if full_text else 0,
                "model_used": settings.WHISPER_MODEL,
                "has_timestamps": include_timestamps,
                "transcription_id": transcription.id,
                "course_id": course_id,
                "smart_chunking": smart_chunking
            }

            self._update_performance_stats(processing_time, audio_duration)

            logger.info(
                f"✅ Transcription completed - Duration: {audio_duration:.2f}s, "
                f"Processing: {processing_time:.2f}s, Speed: {processing_speed:.1f}x, "
                f"Segments: {len(segment_entities)}, DB ID: {transcription.id}"
            )

            return full_text, timestamped_text, segment_entities, metadata

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ Transcription failed: {e}")
            raise Exception(f"Transcription failed: {str(e)}")

    def _create_smart_chunks(
        self,
        transcription_id: int,
        course_id: int,
        segments: List[TranscriptionSegment]
    ) -> List[TranscriptionChunk]:
        """Create optimized chunks for RAG with smart merging - BETTER FOR EMBEDDING"""
        try:
            chunks = []
            current_chunk_text = []
            current_chunk_start = None
            current_chunk_end = None
            current_word_count = 0
            chunk_index = 0
            
            for segment in segments:
                segment_text = segment.text.strip()
                segment_words = len(segment_text.split())
                
                # Start new chunk
                if current_chunk_start is None:
                    current_chunk_start = segment.start_time
                    current_chunk_text = [segment_text]
                    current_chunk_end = segment.end_time
                    current_word_count = segment_words
                    continue
                
                # Check if we should merge or start new chunk
                duration = segment.end_time - current_chunk_start
                
                # Merge conditions:
                # 1. Duration is below minimum
                # 2. Word count is below target AND duration below max
                should_merge = (
                    duration < self.MIN_CHUNK_DURATION or
                    (current_word_count + segment_words < self.TARGET_CHUNK_WORDS 
                     and duration < self.MAX_CHUNK_DURATION)
                )
                
                if should_merge:
                    # Merge into current chunk
                    current_chunk_text.append(segment_text)
                    current_chunk_end = segment.end_time
                    current_word_count += segment_words
                else:
                    # Save current chunk and start new one
                    chunk_data = TranscriptionChunkCreate(
                        transcription_id=transcription_id,
                        course_id=course_id,
                        chunk_text=" ".join(current_chunk_text),
                        chunk_index=chunk_index,
                        start_time=current_chunk_start,
                        end_time=current_chunk_end,
                        milvus_vector_id=None,
                        embedding_generated=False
                    )
                    chunks.append(TranscriptionChunk(**chunk_data.model_dump()))
                    chunk_index += 1
                    
                    # Start new chunk
                    current_chunk_start = segment.start_time
                    current_chunk_text = [segment_text]
                    current_chunk_end = segment.end_time
                    current_word_count = segment_words
            
            # Don't forget the last chunk
            if current_chunk_text:
                chunk_data = TranscriptionChunkCreate(
                    transcription_id=transcription_id,
                    course_id=course_id,
                    chunk_text=" ".join(current_chunk_text),
                    chunk_index=chunk_index,
                    start_time=current_chunk_start,
                    end_time=current_chunk_end,
                    milvus_vector_id=None,
                    embedding_generated=False
                )
                chunks.append(TranscriptionChunk(**chunk_data.model_dump()))

            # Batch insert for efficiency
            if chunks:
                created_chunks = self._batch_create_chunks(chunks)
                logger.info(f"✅ Created {len(created_chunks)} smart chunks (avg {self.TARGET_CHUNK_WORDS} words)")
                return created_chunks
            
            return []

        except Exception as e:
            logger.error(f"❌ Failed to create smart chunks: {e}")
            return []

    def _create_transcription_chunks(
        self,
        transcription_id: int,
        course_id: int,
        segments: List[TranscriptionSegment]
    ) -> List[TranscriptionChunk]:
        """Create transcription chunks from segments (original method)"""
        try:
            chunks = []
            for idx, segment in enumerate(segments):
                chunk_data = TranscriptionChunkCreate(
                    transcription_id=transcription_id,
                    course_id=course_id,
                    chunk_text=segment.text,
                    chunk_index=idx,
                    start_time=segment.start_time,
                    end_time=segment.end_time,
                    milvus_vector_id=None,
                    embedding_generated=False
                )
                chunks.append(TranscriptionChunk(**chunk_data.model_dump()))

            created_chunks = self._batch_create_chunks(chunks)
            logger.info(f"✅ Created {len(created_chunks)} transcription chunks")
            return created_chunks

        except Exception as e:
            logger.error(f"❌ Failed to create chunks: {e}")
            return []

    def _batch_create_chunks(self, chunks: List[TranscriptionChunk]) -> List[TranscriptionChunk]:
        """Batch insert chunks for better performance"""
        if not chunks:
            return []
        
        all_created = []
        
        # Process in batches
        for i in range(0, len(chunks), self.BATCH_SIZE):
            batch = chunks[i:i + self.BATCH_SIZE]
            self.db.add_all(batch)
        
        # Single commit for all
        self.db.commit()
        
        # Refresh all at once
        for chunk in chunks:
            self.db.refresh(chunk)
            all_created.append(chunk)
        
        return all_created

    def _update_performance_stats(self, processing_time, audio_duration):
        """Update performance statistics"""
        self._performance_stats["total_transcriptions"] += 1
        self._performance_stats["total_processing_time"] += processing_time
        if audio_duration > 0:
            current_speed = audio_duration / processing_time
            total = self._performance_stats["total_transcriptions"]
            current_avg = self._performance_stats["avg_processing_speed"]
            new_avg = ((current_avg * (total - 1)) + current_speed) / total
            self._performance_stats["avg_processing_speed"] = new_avg

    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            **self._model_info,
            "performance_stats": self._performance_stats,
            "settings": {
                "model_name": settings.WHISPER_MODEL,
                "device": settings.DEVICE,
                "compute_type": settings.COMPUTE_TYPE
            },
            "chunking_config": {
                "min_chunk_duration": self.MIN_CHUNK_DURATION,
                "max_chunk_duration": self.MAX_CHUNK_DURATION,
                "target_chunk_words": self.TARGET_CHUNK_WORDS
            }
        }

    def get_performance_stats(self) -> Dict:
        """Get performance statistics"""
        return self._performance_stats

    async def close(self):
        """Clean up resources"""
        if self._executor:
            self._executor.shutdown(wait=False)
        logger.info("🔒 Transcription service closed")
