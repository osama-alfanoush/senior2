import os
from pydantic_settings import BaseSettings
from pydantic import ConfigDict

class Settings(BaseSettings):
    model_config = ConfigDict(extra="ignore", env_file=".env")
    # Database
    postgres_url: str = os.getenv("POSTGRES_URL", "postgresql://user:password@localhost:5432/rag_db")
    milvus_url: str = os.getenv("MILVUS_URL", "localhost:19530")
    
    # LLM Settings
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    
    # HuggingFace Settings (OpenAI-compatible API)
    huggingface_api_token: str = os.getenv("HUGGINGFACE_API_TOKEN", "hf_**********")
    # Support both old and new environment variable names
    huggingface_base_url: str = os.getenv("HUGGINGFACE_BASE_URL") or os.getenv("HUGGINGFACE_API_URL", "https://router.huggingface.co/v1")
    # HuggingFace model name - remove :nebius tag as it's not valid in repo ID
    # The :nebius is a deployment tag, not part of the model repo ID
    huggingface_model: str = os.getenv("HUGGINGFACE_MODEL", "meta-llama/Llama-3.3-70B-Instruct:groq")
    use_huggingface_llm: bool = os.getenv("USE_HUGGINGFACE_LLM", "true").lower() == "true"
    
    # Local Model Paths (for ColPali, SigLIP)
    COLPALI_MODEL_PATH: str = os.path.expanduser(os.getenv("COLPALI_MODEL_PATH", "~/Desktop/embedmodels/colpali"))
    SIGLIP_MODEL_PATH: str = os.path.expanduser(os.getenv("SIGLIP_MODEL_PATH", "~/Desktop/embedmodels/siglip"))
    
    # Embedding Settings - Updated to mxbai-embed-large (best for Arabic)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "mxbai-embed-large")
    
    # RAG Settings
    top_k: int = int(os.getenv("TOP_K", "20"))
    enable_query_expansion: bool = os.getenv("ENABLE_QUERY_EXPANSION", "true").lower() == "true"
    
    # Conversation Memory Settings
    memory_size: int = int(os.getenv("MEMORY_SIZE", "5"))  # Last N messages to remember
    
    # YouTube API Settings
    youtube_api_key: str = os.getenv("YOUTUBE_API_KEY", "AIzaSyAseeeKWzB7o0g7Bi2faNyBppq5-Tp6FSQ")
    
    # MinIO Settings (for presigned URLs)
    MINIO_ENDPOINT: str = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    MINIO_ACCESS_KEY: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    MINIO_SECRET_KEY: str = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    MINIO_SECURE: bool = os.getenv("MINIO_SECURE", "false").lower() == "true"
    
    # Offline mode settings
    hf_hub_offline: str = os.getenv("HF_HUB_OFFLINE", "1")
    transformers_offline: str = os.getenv("TRANSFORMERS_OFFLINE", "1")

settings = Settings()
