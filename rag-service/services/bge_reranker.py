"""
BGE Reranker Service
Cross-encoder based reranking for higher accuracy than semantic similarity
"""
import httpx
from typing import List, Dict, Optional
import logging
from config import settings

logger = logging.getLogger(__name__)

# Try to import sentence-transformers for BGE reranker
try:
    from sentence_transformers import CrossEncoder
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("⚠️ sentence-transformers not installed. Install with: pip install sentence-transformers")


class BGEReranker:
    """BGE Reranker using cross-encoder model for higher accuracy"""
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        """
        Initialize BGE Reranker
        
        Args:
            model_name: Model name for reranking (default: bge-reranker-v2-m3)
        """
        self.model_name = model_name
        self.model = None
        self.use_cross_encoder = SENTENCE_TRANSFORMERS_AVAILABLE
        
        if self.use_cross_encoder:
            try:
                # Set environment variable to prevent downloads
                import os
                hf_offline = os.environ.get('HF_HUB_OFFLINE', '0')
                os.environ['HF_HUB_OFFLINE'] = '1'
                
                logger.info(f"🔄 Loading BGE Reranker model: {model_name}...")
                logger.info("🔒 HF_HUB_OFFLINE=1 set to prevent downloads")
                
                # Try with local_files_only if available
                try:
                    self.model = CrossEncoder(model_name, max_length=512, local_files_only=True)
                    logger.info("✅ BGE Reranker loaded successfully (local_files_only=True)")
                except Exception as e1:
                    logger.warning(f"⚠️ local_files_only failed: {e1}, trying without...")
                    # Fallback: rely on HF_HUB_OFFLINE
                    self.model = CrossEncoder(model_name, max_length=512)
                    logger.info("✅ BGE Reranker loaded successfully (HF_HUB_OFFLINE=1)")
                
                # Restore original value
                if hf_offline == '0':
                    os.environ.pop('HF_HUB_OFFLINE', None)
                else:
                    os.environ['HF_HUB_OFFLINE'] = hf_offline
                    
            except Exception as e:
                logger.error(f"❌ Failed to load BGE Reranker: {e}")
                self.use_cross_encoder = False
                logger.warning("⚠️ Falling back to LLM-based reranking")
        else:
            logger.warning("⚠️ sentence-transformers not available, using LLM-based reranking")
    
    def rerank(
        self, 
        query: str, 
        documents: List[Dict], 
        top_k: int = 20
    ) -> List[Dict]:
        """
        Rerank documents using BGE cross-encoder
        
        Args:
            query: Search query
            documents: List of document dicts with 'chunk_text' key
            top_k: Number of top documents to return
        
        Returns:
            Reranked list of documents
        """
        if not documents:
            return []
        
        if self.use_cross_encoder and self.model:
            return self._rerank_with_cross_encoder(query, documents, top_k)
        else:
            # Fallback to LLM-based reranking
            return self._rerank_with_llm(query, documents, top_k)
    
    def _rerank_with_cross_encoder(
        self, 
        query: str, 
        documents: List[Dict], 
        top_k: int
    ) -> List[Dict]:
        """Rerank using cross-encoder model"""
        try:
            # Prepare pairs for cross-encoder
            pairs = [
                [query, doc.get("chunk_text", "")]
                for doc in documents
            ]
            
            # Get scores from cross-encoder
            scores = self.model.predict(pairs)
            
            # Add scores to documents
            for doc, score in zip(documents, scores):
                doc["bge_rerank_score"] = float(score)
            
            # Sort by BGE rerank score
            reranked = sorted(documents, key=lambda x: x.get("bge_rerank_score", 0), reverse=True)
            
            logger.info(f"✅ BGE Reranker: Reranked {len(documents)} → {top_k} documents")
            
            return reranked[:top_k]
        
        except Exception as e:
            logger.error(f"❌ BGE cross-encoder reranking failed: {e}")
            # Fallback to LLM-based
            return self._rerank_with_llm(query, documents, top_k)
    
    def _rerank_with_llm(
        self, 
        query: str, 
        documents: List[Dict], 
        top_k: int
    ) -> List[Dict]:
        """Fallback LLM-based reranking"""
        # Use existing reranker service logic
        from .reranker_service import RerankerService
        reranker = RerankerService()
        return reranker.rerank(query, documents, top_k)

