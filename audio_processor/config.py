"""
Configuration for Audio Processor service with MinIO Integration - OPTIMIZED VERSION
Whisper Large-v3, CPU fallback, MinIO storage, and performance tuning
"""
import os
from functools import lru_cache
from pathlib import Path
import logging
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()

logger = logging.getLogger(__name__)


class Settings:
    """Audio Processor service settings with optimization options"""

    # PostgreSQL connection parameters
    POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "localhost")
    POSTGRES_PORT: str = os.getenv("POSTGRES_PORT", "5432")
    POSTGRES_USER: str = os.getenv("POSTGRES_USER", "user")
    POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "password")
    POSTGRES_DB: str = os.getenv("POSTGRES_DB", "rag_db")

    @property
    def DATABASE_URL(self) -> str:
        """Build full PostgreSQL database URL"""
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    # SQLAlchemy connection pool settings - OPTIMIZED
    DB_POOL_SIZE: int = int(os.getenv("DB_POOL_SIZE", "10"))  # Increased for concurrent operations
    DB_MAX_OVERFLOW: int = int(os.getenv("DB_MAX_OVERFLOW", "20"))  # More overflow capacity
    DB_POOL_TIMEOUT: int = int(os.getenv("DB_POOL_TIMEOUT", "30"))
    DB_POOL_RECYCLE: int = int(os.getenv("DB_POOL_RECYCLE", "1800"))  # Recycle connections every 30 min
    DB_POOL_PRE_PING: bool = os.getenv("DB_POOL_PRE_PING", "true").lower() == "true"  # Check connection health

    # JWT Authentication Settings
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "your-super-secret-jwt-key-change-this-in-production-12345")
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "10080"))

    # MinIO Configuration
    MINIO_HOST: str = os.getenv("MINIO_HOST", "localhost")
    MINIO_PORT: str = os.getenv("MINIO_PORT", "9002")
    MINIO_ACCESS_KEY: str = os.getenv("MINIO_ACCESS_KEY", "admin")
    MINIO_SECRET_KEY: str = os.getenv("MINIO_SECRET_KEY", "adminpassword123")
    MINIO_SECURE: bool = os.getenv("MINIO_SECURE", "false").lower() == "true"
    
    @property
    def MINIO_ENDPOINT(self) -> str:
        return f"{self.MINIO_HOST}:{self.MINIO_PORT}"

    # Application environment and logging
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    DEBUG: bool = ENVIRONMENT == "development"

    # API metadata
    API_TITLE: str = "Audio Processor Service"
    API_DESCRIPTION: str = "Audio transcription, VAD, and MinIO storage - Optimized"
    API_VERSION: str = "2.0.0"

    # Whisper & audio processing settings
    WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "large-v3")
    DEVICE: str = os.getenv("DEVICE", "cpu")
    COMPUTE_TYPE: str = os.getenv("COMPUTE_TYPE", "int8")
    LANGUAGE: str = os.getenv("LANGUAGE", "ar")

    # Audio processing parameters
    TARGET_SAMPLE_RATE: int = int(os.getenv("TARGET_SAMPLE_RATE", "16000"))
    ENABLE_NOISE_REDUCTION: bool = os.getenv("ENABLE_NOISE_REDUCTION", "true").lower() == "true"
    ENABLE_DEEP_ENHANCEMENT: bool = os.getenv("ENABLE_DEEP_ENHANCEMENT", "false").lower() == "true"
    ENABLE_DEREVERBERATION: bool = os.getenv("ENABLE_DEREVERBERATION", "false").lower() == "true"
    AUDIO_NORMALIZATION: bool = os.getenv("AUDIO_NORMALIZATION", "true").lower() == "true"
    NOISE_REDUCTION_STRENGTH: float = float(os.getenv("NOISE_REDUCTION_STRENGTH", "0.1"))

    # Voice Activity Detection (VAD) settings
    VAD_BASE_DIR: Path = Path(os.getenv("VAD_BASE_DIR", "./tmp/audio"))
    TEMP_STORAGE_PATH: Path = Path(os.getenv("TEMP_STORAGE_PATH", "./tmp"))
    
    MIN_SPEECH_DURATION: float = float(os.getenv("MIN_SPEECH_DURATION", "0.5"))
    VAD_ENERGY_THRESHOLD: float = float(os.getenv("VAD_ENERGY_THRESHOLD", "1.0"))
    VAD_AGGRESSIVENESS: int = int(os.getenv("VAD_AGGRESSIVENESS", "2"))

    # NEW: Performance optimization settings
    # Threading configuration
    MAX_AUDIO_WORKERS: int = int(os.getenv("MAX_AUDIO_WORKERS", "4"))
    MAX_TRANSCRIPTION_WORKERS: int = int(os.getenv("MAX_TRANSCRIPTION_WORKERS", "2"))
    
    # Chunking configuration for RAG
    MIN_CHUNK_DURATION: float = float(os.getenv("MIN_CHUNK_DURATION", "2.0"))  # seconds
    MAX_CHUNK_DURATION: float = float(os.getenv("MAX_CHUNK_DURATION", "30.0"))  # seconds
    TARGET_CHUNK_WORDS: int = int(os.getenv("TARGET_CHUNK_WORDS", "50"))  # words per chunk
    CHUNK_BATCH_SIZE: int = int(os.getenv("CHUNK_BATCH_SIZE", "100"))  # batch insert size
    
    # Memory management
    MAX_AUDIO_DURATION: int = int(os.getenv("MAX_AUDIO_DURATION", "3600"))  # 1 hour max
    STREAMING_CHUNK_SIZE: int = int(os.getenv("STREAMING_CHUNK_SIZE", "1048576"))  # 1MB
    
    # Cleanup settings
    TEMP_FILE_MAX_AGE_HOURS: int = int(os.getenv("TEMP_FILE_MAX_AGE_HOURS", "24"))
    VAD_SEGMENT_MAX_AGE_HOURS: int = int(os.getenv("VAD_SEGMENT_MAX_AGE_HOURS", "48"))
    ENABLE_AUTO_CLEANUP: bool = os.getenv("ENABLE_AUTO_CLEANUP", "true").lower() == "true"
    
    # VAD segment processing
    VAD_MERGE_GAP_THRESHOLD: float = float(os.getenv("VAD_MERGE_GAP_THRESHOLD", "0.3"))
    VAD_MIN_SEGMENT_DURATION: float = float(os.getenv("VAD_MIN_SEGMENT_DURATION", "0.25"))
    VAD_MAX_SEGMENT_DURATION: float = float(os.getenv("VAD_MAX_SEGMENT_DURATION", "60.0"))
    
    # Model caching
    PREWARM_MODELS: bool = os.getenv("PREWARM_MODELS", "true").lower() == "true"
    CACHE_MODELS: bool = os.getenv("CACHE_MODELS", "true").lower() == "true"

    # Properties for backward compatibility
    @property
    def vad_base_dir(self) -> Path:
        return self.VAD_BASE_DIR

    @property
    def min_speech_duration(self) -> float:
        return self.MIN_SPEECH_DURATION

    @property
    def vad_energy_threshold(self) -> float:
        return self.VAD_ENERGY_THRESHOLD

    @property
    def vad_aggressiveness(self) -> int:
        return self.VAD_AGGRESSIVENESS

    @property
    def target_sample_rate(self) -> int:
        return self.TARGET_SAMPLE_RATE

    @property
    def enable_noise_reduction(self) -> bool:
        return self.ENABLE_NOISE_REDUCTION

    @property
    def enable_deep_enhancement(self) -> bool:
        return self.ENABLE_DEEP_ENHANCEMENT

    @property
    def enable_dereverberation(self) -> bool:
        return self.ENABLE_DEREVERBERATION

    @property
    def audio_normalization(self) -> bool:
        return self.AUDIO_NORMALIZATION
    
    @property
    def noise_reduction_strength(self) -> float:
        return self.NOISE_REDUCTION_STRENGTH

    def __init__(self):
        logger.info(f"📋 Loading Audio Processor config for {self.ENVIRONMENT}")
        logger.info(f"📊 Database: {self.DATABASE_URL.split('@')[1] if '@' in self.DATABASE_URL else 'Unknown'}")
        logger.info(f"🗄️  MinIO: {self.MINIO_ENDPOINT}")
        logger.info(f"🎤 Whisper: {self.WHISPER_MODEL}, Device: {self.DEVICE}, Compute: {self.COMPUTE_TYPE}")
        logger.info(f"🔐 JWT: Enabled with {self.JWT_ALGORITHM}")
        logger.info(f"⚡ Performance: Workers={self.MAX_AUDIO_WORKERS}, Chunk Words={self.TARGET_CHUNK_WORDS}")
        
        # Create temp directories
        self.VAD_BASE_DIR.mkdir(parents=True, exist_ok=True)
        self.TEMP_STORAGE_PATH.mkdir(parents=True, exist_ok=True)
    
    def get_optimization_summary(self) -> dict:
        """Return a summary of optimization settings"""
        return {
            "threading": {
                "audio_workers": self.MAX_AUDIO_WORKERS,
                "transcription_workers": self.MAX_TRANSCRIPTION_WORKERS
            },
            "chunking": {
                "min_duration": self.MIN_CHUNK_DURATION,
                "max_duration": self.MAX_CHUNK_DURATION,
                "target_words": self.TARGET_CHUNK_WORDS,
                "batch_size": self.CHUNK_BATCH_SIZE
            },
            "memory": {
                "max_audio_duration": self.MAX_AUDIO_DURATION,
                "streaming_chunk_size": self.STREAMING_CHUNK_SIZE
            },
            "cleanup": {
                "auto_cleanup": self.ENABLE_AUTO_CLEANUP,
                "temp_max_age_hours": self.TEMP_FILE_MAX_AGE_HOURS,
                "vad_max_age_hours": self.VAD_SEGMENT_MAX_AGE_HOURS
            },
            "vad": {
                "merge_gap": self.VAD_MERGE_GAP_THRESHOLD,
                "min_segment": self.VAD_MIN_SEGMENT_DURATION,
                "max_segment": self.VAD_MAX_SEGMENT_DURATION
            },
            "models": {
                "prewarm": self.PREWARM_MODELS,
                "cache": self.CACHE_MODELS
            }
        }


@lru_cache()
def get_settings() -> Settings:
    """Return cached Settings instance"""
    return Settings()


settings = get_settings()
