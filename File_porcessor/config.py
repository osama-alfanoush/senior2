"""
Configuration for PDF Processor Service
Complete settings with AI models, chunking, and Arabic processing
"""
import os
from functools import lru_cache
import logging
from pathlib import Path
from dotenv import load_dotenv


# Load environment variables from .env file
load_dotenv()


logger = logging.getLogger(__name__)



class Settings:
    """PDF Processor Service settings - Complete configuration"""
    
    # ============================================
    # PostgreSQL Configuration
    # ============================================
    POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "localhost")
    POSTGRES_PORT: str = os.getenv("POSTGRES_PORT", "5432")
    POSTGRES_USER: str = os.getenv("POSTGRES_USER", "user")
    POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "password")
    POSTGRES_DB: str = os.getenv("POSTGRES_DB", "rag_db")


    @property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


    # Database Pool Settings
    DB_POOL_SIZE: int = int(os.getenv("DB_POOL_SIZE", "5"))
    DB_MAX_OVERFLOW: int = int(os.getenv("DB_MAX_OVERFLOW", "10"))
    DB_POOL_TIMEOUT: int = int(os.getenv("DB_POOL_TIMEOUT", "30"))
    DB_POOL_RECYCLE: int = int(os.getenv("DB_POOL_RECYCLE", "3600"))
    
    # ============================================
    # JWT Settings (must match Auth Service)
    # ============================================
    SECRET_KEY: str = os.getenv("SECRET_KEY", "your-secret-key-change-in-production-please")
    ALGORITHM: str = "HS256"
    
    # ============================================
    # Auth Service URL
    # ============================================
    AUTH_SERVICE_URL: str = os.getenv("AUTH_SERVICE_URL", "http://localhost:2006")
    
    # ============================================
    # MinIO Configuration
    # ============================================
    MINIO_HOST: str = os.getenv("MINIO_HOST", "localhost")
    MINIO_PORT: str = os.getenv("MINIO_PORT", "9002")
    MINIO_ACCESS_KEY: str = os.getenv("MINIO_ACCESS_KEY", "admin")
    MINIO_SECRET_KEY: str = os.getenv("MINIO_SECRET_KEY", "adminpassword123")
    MINIO_SECURE: bool = os.getenv("MINIO_SECURE", "false").lower() == "true"
    
    @property
    def MINIO_ENDPOINT(self) -> str:
        return f"{self.MINIO_HOST}:{self.MINIO_PORT}"
    
    # ============================================
    # AI Models Configuration
    # ============================================
    
    # Ollama Settings
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "localhost")
    OLLAMA_PORT: str = os.getenv("OLLAMA_PORT", "11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "gemma3:4b")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "mxbai-embed-large")
    
    @property
    def OLLAMA_URL(self) -> str:
        return f"http://{self.OLLAMA_HOST}:{self.OLLAMA_PORT}"
    
    # HuggingFace Settings (fallback)
    HUGGINGFACE_API_TOKEN: str = os.getenv("HUGGINGFACE_API_TOKEN", "")
    HUGGINGFACE_API_URL: str = os.getenv(
        "HUGGINGFACE_API_URL", 
        "https://api-inference.huggingface.co/models/Qwen/Qwen2.5-14B-Instruct"
    )
    USE_HUGGINGFACE_LLM: bool = os.getenv("USE_HUGGINGFACE_LLM", "false").lower() == "true"
    
    # ============================================
    # PDF Processing Settings
    # ============================================
    
    # Text Extraction
    EXTRACTION_METHOD: str = os.getenv("EXTRACTION_METHOD", "auto")  # auto, pdfplumber, pymupdf
    MAX_PDF_SIZE_MB: int = int(os.getenv("MAX_PDF_SIZE_MB", "50"))
    
    # Chunking Strategy
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))  # characters
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    MIN_CHUNK_SIZE: int = int(os.getenv("MIN_CHUNK_SIZE", "100"))
    MAX_CHUNK_SIZE: int = int(os.getenv("MAX_CHUNK_SIZE", "2000"))
    
    # ============================================
    # Arabic Text Processing (BiDi v2.0)
    # ============================================
    ENABLE_ARABIC_NORMALIZATION: bool = True   # ✅ ENABLED - Basic normalization (spaces, etc.)
    AUTO_FIX_REVERSED_ARABIC: bool = False       # ✅ ENABLED - Unicode BiDi algorithm (UAX #9)
    USE_BIDI_ALGORITHM: bool = True              # ✅ ENABLED - Standards-based BiDi processing
    
    # Image Processing
    EXTRACT_PDF_IMAGES: bool = os.getenv("EXTRACT_PDF_IMAGES", "true").lower() == "true"
    IMAGE_DPI: int = int(os.getenv("IMAGE_DPI", "150"))
    IMAGE_FORMAT: str = os.getenv("IMAGE_FORMAT", "PNG")
    MAX_IMAGE_SIZE: int = int(os.getenv("MAX_IMAGE_SIZE", "2048"))  # pixels
    
    # ============================================
    # Vector Database (Milvus)
    # ============================================
    
    MILVUS_HOST: str = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT: str = os.getenv("MILVUS_PORT", "19530")
    MILVUS_COLLECTION_TEXT: str = os.getenv("MILVUS_COLLECTION_TEXT", "pdf_text_embeddings")
    MILVUS_COLLECTION_IMAGE: str = os.getenv("MILVUS_COLLECTION_IMAGE", "pdf_image_embeddings")
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "5"))
    
    @property
    def MILVUS_URL(self) -> str:
        return f"{self.MILVUS_HOST}:{self.MILVUS_PORT}"
    
    # ============================================
    # Performance & Limits
    # ============================================
    
    MAX_CONCURRENT_UPLOADS: int = int(os.getenv("MAX_CONCURRENT_UPLOADS", "3"))
    PROCESSING_TIMEOUT: int = int(os.getenv("PROCESSING_TIMEOUT", "300"))  # seconds
    CLEANUP_TEMP_FILES: bool = os.getenv("CLEANUP_TEMP_FILES", "true").lower() == "true"
    CLEANUP_AFTER_DAYS: int = int(os.getenv("CLEANUP_AFTER_DAYS", "1"))
    
    # ============================================
    # Environment Settings
    # ============================================
    
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    DEBUG: bool = ENVIRONMENT == "development"
    
    # ============================================
    # API Info
    # ============================================
    
    API_TITLE: str = "PDF Processor Service"
    API_VERSION: str = "2.0.0"
    API_DESCRIPTION: str = "Advanced PDF processing with Arabic support and vector embeddings"
    
    # ============================================
    # Logging Configuration
    # ============================================
    
    LOG_FORMAT: str = os.getenv(
        "LOG_FORMAT",
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    LOG_FILE: str = os.getenv("LOG_FILE", "pdf_processor.log")
    ENABLE_FILE_LOGGING: bool = os.getenv("ENABLE_FILE_LOGGING", "false").lower() == "true"
    
    # ============================================
    # Local Storage
    # ============================================
    
    TEMP_STORAGE_PATH: Path = Path(os.getenv("TEMP_STORAGE_PATH", "./temp_files"))
    
    def __init__(self):
        """Initialize settings and log configuration"""
        logger.info(f"📋 Loading PDF Processor Service v{self.API_VERSION}")
        logger.info(f"🌍 Environment: {self.ENVIRONMENT}")
        logger.info(f"📊 Database: {self.DATABASE_URL.split('@')[1] if '@' in self.DATABASE_URL else 'Unknown'}")
        logger.info(f"🗄️  MinIO: {self.MINIO_ENDPOINT}")
        logger.info(f"🔐 Auth Service: {self.AUTH_SERVICE_URL}")
        logger.info(f"🤖 Ollama: {self.OLLAMA_URL} (model: {self.OLLAMA_MODEL})")
        logger.info(f"🔍 Milvus: {self.MILVUS_URL}")
        logger.info(f"📄 PDF Max Size: {self.MAX_PDF_SIZE_MB}MB")
        logger.info(f"✂️  Chunking: {self.CHUNK_SIZE} chars (overlap: {self.CHUNK_OVERLAP})")
        logger.info(f"🌐 Arabic Normalization: {'Enabled' if self.ENABLE_ARABIC_NORMALIZATION else 'Disabled'}")
        logger.info(f"🔧 Auto-fix Reversed Arabic: {'Enabled' if self.AUTO_FIX_REVERSED_ARABIC else 'Disabled'}")
        
        # Create temp directory if it doesn't exist
        self.TEMP_STORAGE_PATH.mkdir(parents=True, exist_ok=True)
        logger.info(f"📁 Temp Storage: {self.TEMP_STORAGE_PATH}")
        
        # Validate critical settings
        self._validate_settings()
    
    def _validate_settings(self):
        """Validate critical configuration"""
        warnings = []
        errors = []
        
        # Check SECRET_KEY
        if not self.SECRET_KEY or self.SECRET_KEY == "your-secret-key-change-in-production-please":
            if self.ENVIRONMENT == "production":
                errors.append("SECRET_KEY must be set in production!")
            else:
                warnings.append("Using default SECRET_KEY - NOT SECURE for production!")
        
        # Check PDF size limits
        if self.MAX_PDF_SIZE_MB > 100:
            warnings.append(f"MAX_PDF_SIZE_MB is {self.MAX_PDF_SIZE_MB}MB - very large files may cause issues")
        
        # Check chunking parameters
        if self.CHUNK_SIZE < 100 or self.CHUNK_SIZE > 5000:
            warnings.append(f"CHUNK_SIZE is {self.CHUNK_SIZE} - recommend 500-2000 for optimal results")
        
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            errors.append(f"CHUNK_OVERLAP ({self.CHUNK_OVERLAP}) must be less than CHUNK_SIZE ({self.CHUNK_SIZE})")
        
        # Check MinIO connection
        if not self.MINIO_ACCESS_KEY or not self.MINIO_SECRET_KEY:
            errors.append("MinIO credentials not set!")
        
        # Log warnings
        for warning in warnings:
            logger.warning(f"⚠️  {warning}")
        
        # Raise errors
        if errors:
            error_msg = "\n".join([f"❌ {err}" for err in errors])
            raise ValueError(f"Configuration validation failed:\n{error_msg}")
        
        logger.info("✅ Configuration validated successfully")



@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()



# Global settings instance
settings = get_settings()
