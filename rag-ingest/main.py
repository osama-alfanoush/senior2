from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from routes.ingest import router as ingest_router
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Ingest Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest_router, prefix="/api/v1")

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "rag-ingest"}

if __name__ == "__main__":
    logger.info("🚀 Starting RAG Ingest Service on port 8004")
    uvicorn.run(app, host="0.0.0.0", port=8004)
