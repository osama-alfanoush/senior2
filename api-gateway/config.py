"""
API Gateway Configuration
Modern, type-safe configuration with Pydantic Settings
NO DATABASE - Gateway is stateless, just routes requests
"""
import os
from functools import lru_cache
from typing import List
from pydantic_settings import BaseSettings
from pydantic import Field
import logging

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """
    Application settings with Pydantic validation
    All settings loaded from environment variables
    """
    
    # ============= APPLICATION =============
    APP_NAME: str = Field(default="SPU API Gateway", env="APP_NAME")
    APP_VERSION: str = Field(default="2.0.1", env="APP_VERSION")  # Updated version
    APP_DESCRIPTION: str = Field(
        default="SPU RAG System - API Gateway for Microservices",
        env="APP_DESCRIPTION"
    )
    ENVIRONMENT: str = Field(default="development", env="ENVIRONMENT")
    DEBUG: bool = Field(default=True, env="DEBUG")
    
    # ============= SERVER =============
    HOST: str = Field(default="0.0.0.0", env="HOST")
    PORT: int = Field(default=2000, env="PORT")
    WORKERS: int = Field(default=4, env="WORKERS")
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    
    # ============= MICROSERVICES URLs =============
    # Auth Service (JWT Authentication)
    AUTH_SERVICE_URL: str = Field(
        default="http://localhost:2006",
        env="AUTH_SERVICE_URL"
    )
    
    # PDF Processor Service
    PDF_PROCESSOR_URL: str = Field(
        default="http://localhost:2002",
        env="PDF_PROCESSOR_URL"
    )
    
    # Audio Processor Service (Whisper Transcription)
    AUDIO_PROCESSOR_URL: str = Field(
        default="http://localhost:2003",
        env="AUDIO_PROCESSOR_URL"
    )
    
    # Course Processor Service
    COURSE_PROCESSOR_URL: str = Field(
        default="http://localhost:2005",
        env="COURSE_PROCESSOR_URL"
    )
    
    # ============= RAG MICROSERVICES =============
    # RAG Ingest Service (Embedding & Vector Storage)
    RAG_INGEST_URL: str = Field(
        default="http://localhost:8004",
        env="RAG_INGEST_URL"
    )
    
    # RAG Query Service (Semantic Search & Answer Generation)
    RAG_QUERY_URL: str = Field(
        default="http://localhost:8005",
        env="RAG_QUERY_URL"
    )
    
    # Deprecated (kept for backward compatibility)
    RAG_SERVICE_URL: str = Field(
        default="http://localhost:8007",
        env="RAG_SERVICE_URL"
    )
    
    FILES_PROCESSOR_URL: str = Field(
        default="http://localhost:2002",
        env="FILES_PROCESSOR_URL"
    )
    
    CONTENT_RETRIEVAL_URL: str = Field(
        default="http://localhost:8007",
        env="CONTENT_RETRIEVAL_URL"
    )
    
    # ============= CORS CONFIGURATION =============
    CORS_ORIGINS: List[str] = Field(
        default=[
            # React Development
            "http://localhost:3000",
            "http://localhost:3001",
            "http://localhost:3002",
            "http://127.0.0.1:3000",
            # Vite Development
            "http://localhost:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5173",
            # Next.js Development
            "http://localhost:3000",
            # Allow all for development (REMOVE IN PRODUCTION!)
            "*"
        ],
        env="CORS_ORIGINS"
    )
    
    CORS_ALLOW_CREDENTIALS: bool = Field(default=True, env="CORS_ALLOW_CREDENTIALS")
    
    CORS_ALLOW_METHODS: List[str] = Field(
        default=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
        env="CORS_ALLOW_METHODS"
    )
    
    CORS_ALLOW_HEADERS: List[str] = Field(
        default=[
            "Accept",
            "Accept-Language",
            "Content-Type",
            "Authorization",
            "X-Requested-With",
            "X-CSRF-Token",
            "X-Request-ID",
        ],
        env="CORS_ALLOW_HEADERS"
    )
    
    # ============= REQUEST SETTINGS =============
    REQUEST_TIMEOUT: int = Field(default=300, env="REQUEST_TIMEOUT")  # 5 minutes
    MAX_UPLOAD_SIZE_MB: int = Field(default=50, env="MAX_UPLOAD_SIZE_MB")  # 50MB limit
    
    # ============= SECURITY =============
    ALLOWED_HOSTS: List[str] = Field(
        default=["localhost", "127.0.0.1", "0.0.0.0"],
        env="ALLOWED_HOSTS"
    )
    
    # ============= MONITORING =============
    ENABLE_METRICS: bool = Field(default=True, env="ENABLE_METRICS")
    ENABLE_TRACING: bool = Field(default=False, env="ENABLE_TRACING")
    
    class Config:
        """Pydantic configuration"""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
    
    def log_configuration(self):
        """Log important configuration at startup"""
        logger.info("=" * 70)
        logger.info("🚀 API GATEWAY CONFIGURATION")
        logger.info("=" * 70)
        logger.info(f"📌 Application: {self.APP_NAME} v{self.APP_VERSION}")
        logger.info(f"🌍 Environment: {self.ENVIRONMENT}")
        logger.info(f"🔒 Debug Mode: {self.DEBUG}")
        logger.info(f"🎧 Server: {self.HOST}:{self.PORT}")
        logger.info(f"👷 Workers: {self.WORKERS}")
        logger.info("")
        logger.info("🔗 Microservices Configuration:")
        logger.info(f"   • Auth Service:       {self.AUTH_SERVICE_URL}")
        logger.info(f"   • PDF Processor:      {self.PDF_PROCESSOR_URL}")
        logger.info(f"   • Audio Processor:    {self.AUDIO_PROCESSOR_URL}")
        logger.info(f"   • Course Processor:   {self.COURSE_PROCESSOR_URL}")
        logger.info(f"   • RAG Ingest:         {self.RAG_INGEST_URL}")
        logger.info(f"   • RAG Query:          {self.RAG_QUERY_URL}")
        logger.info("")
        logger.info("🌐 CORS & Security:")
        logger.info(f"   • CORS Origins: {len(self.CORS_ORIGINS)} configured")
        logger.info(f"   • Max Upload Size: {self.MAX_UPLOAD_SIZE_MB} MB")
        logger.info(f"   • Request Timeout: {self.REQUEST_TIMEOUT}s")
        logger.info(f"   • Allowed Hosts: {', '.join(self.ALLOWED_HOSTS)}")
        logger.info("=" * 70)


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance (singleton pattern)"""
    return Settings()


# Export singleton instance
settings = get_settings()
