"""
Text Analysis routes
Proxy all requests to Text Analysis Service (Summarization, Key Points)
"""
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import Optional
from services.service_client import service_client
from config import settings
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/analysis")


class SummarizeRequest(BaseModel):
    """Text summarization request"""
    text: str
    max_length: int = 150
    min_length: int = 30
    language: str = "en"


class KeyPointsRequest(BaseModel):
    """Key points extraction request"""
    text: str
    num_points: int = 5
    language: str = "en"


class AnalyzeRequest(BaseModel):
    """General text analysis request"""
    text: str
    analysis_type: str = "comprehensive"  # summary, keypoints, sentiment, comprehensive


@router.post("/summarize")
async def summarize_text(request_data: SummarizeRequest, request: Request):
    """
    Summarize text using BART or similar model
    Returns concise summary of input text
    """
    logger.info(f"📌 Summarizing text ({len(request_data.text)} chars)")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.TEXT_ANALYSIS_URL,
        endpoint="/summarize",
        method="POST",
        json_data=request_data.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("error"))
    
    logger.info(f"✅ Text summarized successfully")
    return result


@router.post("/key-points")
async def extract_key_points(request_data: KeyPointsRequest, request: Request):
    """
    Extract key points from text
    Returns list of important points/topics
    """
    logger.info(f"🎯 Extracting key points ({len(request_data.text)} chars)")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.TEXT_ANALYSIS_URL,
        endpoint="/key-points",
        method="POST",
        json_data=request_data.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("error"))
    
    logger.info(f"✅ Key points extracted successfully")
    return result


@router.post("/analyze")
async def analyze_text(request_data: AnalyzeRequest, request: Request):
    """
    Comprehensive text analysis
    Includes summary, key points, sentiment, etc.
    """
    logger.info(f"🔬 Analyzing text: {request_data.analysis_type}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.TEXT_ANALYSIS_URL,
        endpoint="/analyze",
        method="POST",
        json_data=request_data.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("error"))
    
    logger.info(f"✅ Text analysis complete")
    return result


@router.post("/batch-summarize")
async def batch_summarize(texts: list[str], request: Request):
    """Summarize multiple texts in batch"""
    logger.info(f"📌 Batch summarizing {len(texts)} texts")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.TEXT_ANALYSIS_URL,
        endpoint="/batch-summarize",
        method="POST",
        json_data={"texts": texts},
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("error"))
    
    logger.info(f"✅ Batch summarization complete")
    return result
