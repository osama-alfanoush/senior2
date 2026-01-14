import httpx
from typing import List
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

logger = logging.getLogger(__name__)

class EmbeddingService:
    def __init__(self, ollama_url: str = "http://localhost:11434", model: str = "mxbai-embed-large"):
        self.ollama_url = ollama_url
        # Updated to mxbai-embed-large - best for Arabic (97.1% MTEB, excellent Arabic support)
        self.model = model
        self.max_workers = 4  # Parallel requests to Ollama
        self.max_retries = 3  # Maximum retry attempts per embedding
        logger.info(f"✅ Using Ollama {self.model} (mxbai-embed-large - 1024 dims, excellent Arabic, max_workers={self.max_workers}, max_retries={self.max_retries})")
    
    def _embed_single_with_retry(self, text: str, retry_count: int = 0) -> List[float]:
        """Embed single text with retry logic"""
        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/embed",
                    json={"model": self.model, "input": text}
                )
                response.raise_for_status()
                result = response.json()
                # Ollama returns "embedding" (singular) or "embeddings" (plural)
                if "embedding" in result:
                    return result["embedding"]
                elif "embeddings" in result:
                    return result["embeddings"][0]
                else:
                    raise ValueError(f"Unexpected response format: {result.keys()}")
        except Exception as e:
            if retry_count < self.max_retries:
                wait_time = (retry_count + 1) * 2  # Exponential backoff: 2s, 4s, 6s
                logger.warning(f"⚠️ Embedding failed (attempt {retry_count + 1}/{self.max_retries}), retrying in {wait_time}s: {e}")
                time.sleep(wait_time)
                return self._embed_single_with_retry(text, retry_count + 1)
            else:
                logger.error(f"❌ Embedding failed after {self.max_retries} retries: {e}")
                raise
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        
        start_time = time.time()
        logger.info(f"🔄 Embedding {len(texts)} texts...")
        
        embeddings = [None] * len(texts)
        failed_indices = []
        
        def embed_single(index: int, text: str):
            try:
                embedding = self._embed_single_with_retry(text)
                return index, embedding
            except Exception as e:
                logger.error(f"❌ Embedding failed for index {index} after all retries: {e}")
                return index, None
        
        # Parallel embedding
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(embed_single, i, text): i for i, text in enumerate(texts)}
            
            completed = 0
            for future in as_completed(futures):
                index, embedding = future.result()
                if embedding:
                    embeddings[index] = embedding
                else:
                    failed_indices.append(index)
                completed += 1
                
                if completed % 10 == 0:
                    logger.info(f"  Progress: {completed}/{len(texts)}")
        
        # Filter out failed embeddings
        valid_embeddings = [e for e in embeddings if e is not None]
        failed_count = len(failed_indices)
        
        duration = round(time.time() - start_time, 2)
        success_rate = (len(valid_embeddings) / len(texts)) * 100
        
        if failed_count > 0:
            logger.warning(f"⚠️ Embedded {len(valid_embeddings)}/{len(texts)} ({success_rate:.1f}%) in {duration}s - {failed_count} failed")
        else:
            logger.info(f"✅ Embedded {len(valid_embeddings)}/{len(texts)} (100%) in {duration}s")
        
        return valid_embeddings
