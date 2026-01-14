import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ✅ FIXED: Use correct database name
    postgres_url: str = os.getenv(
        "POSTGRES_URL", 
        "postgresql://user:password@localhost:5432/rag_db"  # ✅ Changed to rag_db
    )
    milvus_url: str = os.getenv("MILVUS_URL", "localhost:19530")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "mxbai-embed-large")
    
    # MinIO settings
    MINIO_ENDPOINT: str = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    MINIO_ACCESS_KEY: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    MINIO_SECRET_KEY: str = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    MINIO_SECURE: bool = os.getenv("MINIO_SECURE", "false").lower() == "true"
    
    # Performance tuning
    batch_size: int = int(os.getenv("BATCH_SIZE", "100"))
    max_workers: int = int(os.getenv("MAX_WORKERS", "4"))
    target_batch_duration: float = float(os.getenv("TARGET_BATCH_DURATION", "5.0"))
    
    # Embedding dimensions
    TEXT_EMBEDDING_DIM: int = 1024  # mxbai-embed-large
    COLPALI_EMBEDDING_DIM: int = 128  # ColPali dimension
    SIGLIP_EMBEDDING_DIM: int = 768   # SigLIP dimension
    
    # Semantic chunking (Week 2 feature)
    use_semantic_chunking: bool = True  # Enable semantic chunking by default
    
    class Config:
        env_file = ".env"


settings = Settings()
