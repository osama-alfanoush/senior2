import httpx
from typing import List
import logging
from config import settings

logger = logging.getLogger(__name__)

class EmbeddingService:
    def __init__(self):
        self.ollama_url = settings.ollama_url
        # Updated to mxbai-embed-large - best for Arabic (97.1% MTEB, excellent Arabic support)
        self.model = getattr(settings, 'embedding_model', 'mxbai-embed-large')
        logger.info(f"✅ Embedding service initialized: {self.model} (via Ollama - 1024 dimensions, excellent Arabic support)")
    
    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for user query using Ollama
        
        Model: mxbai-embed-large
        Dimensions: 1024
        Performance: 97.1% MTEB accuracy, excellent Arabic
        """
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/embed",
                    json={"model": self.model, "input": query}
                )
                response.raise_for_status()
                result = response.json()
                
                # Try different response formats
                if "embedding" in result:
                    embedding = result["embedding"]  # Ollama returns "embedding" (singular)
                    logger.info(f"✅ Query embedded: {len(embedding)} dimensions ({self.model})")
                    return embedding
                elif "embeddings" in result:
                    # Fallback: old format (plural)
                    embedding = result["embeddings"][0] if isinstance(result["embeddings"], list) else result["embeddings"]
                    logger.info(f"✅ Query embedded (fallback format): {len(embedding)} dimensions")
                    return embedding
                else:
                    raise KeyError(f"Neither 'embedding' nor 'embeddings' found in response: {list(result.keys())}")
        except Exception as e:
            logger.error(f"❌ Embedding failed: {e}")
            raise
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts (batch processing)
        
        Note: Ollama processes one at a time, but we can parallelize with async
        """
        embeddings = []
        for text in texts:
            embeddings.append(self.embed_query(text))
        return embeddings
    
    def embed_with_boost(
        self,
        text: str,
        important_terms: List[str] = None,
        boost_weight: float = 0.3
    ) -> List[float]:
        """
        Generate embedding with boosted important terms.
        
        Args:
            text: Original text
            important_terms: Terms to boost (e.g., ["mandibular", "first", "molar"])
            boost_weight: Weight for boosted terms (0.0-1.0)
        
        Returns: Boosted embedding
        """
        import numpy as np
        
        # Get base embedding
        base_embedding = np.array(self.embed_query(text))
        
        if not important_terms or len(important_terms) == 0:
            return base_embedding.tolist()
        
        # Create boosted query by repeating important terms
        boosted_text = text + " " + " ".join(important_terms * 2)
        boosted_embedding = np.array(self.embed_query(boosted_text))
        
        # Weighted combination
        final_embedding = (1 - boost_weight) * base_embedding + boost_weight * boosted_embedding
        
        # Normalize
        norm = np.linalg.norm(final_embedding)
        if norm > 0:
            final_embedding = final_embedding / norm
        
        logger.info(f"✅ Generated boosted embedding with {len(important_terms)} important terms (boost={boost_weight})")
        return final_embedding.tolist()
