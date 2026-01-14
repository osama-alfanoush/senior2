from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
from routes.query import router as query_router
from routes.quiz import router as quiz_router
from database.init_db import init_database
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - initialize database on startup"""
    logger.info("🚀 Starting RAG Query Service with Memory...")
    
    # Initialize database tables
    try:
        init_database()
        logger.info("✅ Database initialized successfully")
    except Exception as e:
        logger.error(f"⚠️ Database initialization warning: {e}")
        # Continue anyway - tables might already exist
    
    yield
    
    # Cleanup on shutdown
    logger.info("👋 Shutting down RAG Query Service...")


app = FastAPI(
    title="RAG Query Service with Memory",
    description="""
## Advanced RAG Query System with Conversation Memory

This service provides semantic search and answer generation for course content, 
with persistent conversation memory for contextual follow-up questions.

### Key Features:
- 🧠 **Conversation Memory**: Remembers last 5 messages for context
- 🔍 **Advanced Query Rewriting**: HyDE, Step-back, Multi-query, Decompose
- ⚡ **Hybrid Search**: Semantic + keyword matching
- 🎯 **Self-RAG**: Auto-validates and corrects answers
- 💾 **Persistent Storage**: All chats stored in PostgreSQL
- 📊 **Feedback Collection**: Rate and review responses

### New Endpoints:
- `POST /api/v1/query/` - Query with optional memory
- `GET /api/v1/query/conversations/{user_id}` - List user conversations
- `GET /api/v1/query/conversations/{user_id}/{conv_id}` - Get conversation detail
- `POST /api/v1/query/feedback` - Submit response feedback
    """,
    version="3.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(query_router, prefix="/api/v1")
app.include_router(quiz_router, prefix="/api/v1")

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "rag-query"}

@app.get("/")
async def root():
    return {
        "message": "RAG Query Service with Conversation Memory",
        "docs": "/docs",
        "version": "3.0.0",
        "features": [
            "Conversation Memory (last 5 messages)",
            "Chat History Storage",
            "Query Rewriting (HyDE, Step-back, Multi-query)",
            "Self-RAG Validation",
            "Feedback Collection"
        ]
    }

if __name__ == "__main__":
    logger.info("🚀 Starting RAG Query Service on port 8005")
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8005,
        log_level="info"  # Explicitly set to info to show all diagnostic logs
    )
