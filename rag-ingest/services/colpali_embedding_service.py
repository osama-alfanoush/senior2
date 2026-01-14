"""
ColPali Embedding Service - Full Page Image Embeddings
Uses local model from Desktop/embedmodels/colpali if available
"""
import logging
import os
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
from PIL import Image

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    # Try correct import path for ColPali
    from colpali_engine.models.paligemma import ColPali, ColPaliProcessor
    COLPALI_AVAILABLE = True
except ImportError:
    try:
        # Fallback to old import path
        from colpali_engine.models import ColPali
        from colpali_engine.processors import ColPaliProcessor
        COLPALI_AVAILABLE = True
    except ImportError:
        COLPALI_AVAILABLE = False
        logging.warning("⚠️ ColPali not installed. Install with: pip install colpali-engine")

logger = logging.getLogger(__name__)

# Local model path
DESKTOP = Path.home() / "Desktop"
COLPALI_MODEL_DIR = DESKTOP / "embedmodels" / "colpali" / "colpali-v1.2"  # Updated to specific path
COLPALI_MODEL_NAME = "vidore/colpali-v1.2"
COLPALI_FALLBACK_DIR = DESKTOP / "embedmodels" / "colpali"  # Fallback to parent directory


class ColPaliEmbeddingService:
    """Generate embeddings for full-page screenshots using ColPali"""
    
    def __init__(self, model_name: str = None, device: str = "cuda", use_local: bool = True):
        if not COLPALI_AVAILABLE:
            raise ImportError("ColPali is not installed")
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is not installed")
        
        self.model_name = model_name or COLPALI_MODEL_NAME
        self.device = device
        self.use_local = use_local
        self.model = None
        self.processor = None
        self.is_loaded = False
        
        # Determine model path (try specific path first, then fallback)
        if use_local:
            if COLPALI_MODEL_DIR.exists():
                self.model_path = str(COLPALI_MODEL_DIR)
                logger.info(f"✅ Using local ColPali model from: {self.model_path}")
            elif COLPALI_FALLBACK_DIR.exists():
                self.model_path = str(COLPALI_FALLBACK_DIR)
                logger.info(f"✅ Using local ColPali model from (fallback): {self.model_path}")
            else:
                self.model_path = None
                logger.info(f"⚠️ Local ColPali not found, using HuggingFace: {self.model_name}")
        else:
            self.model_path = None
            logger.info(f"✅ Using HuggingFace ColPali model: {self.model_name}")
        
        logger.info(f"✅ ColPaliEmbeddingService initialized (device: {device})")
    
    def load_model(self):
        """Load ColPali model (called once)"""
        if self.is_loaded:
            return
        
        try:
            logger.info("🔄 Loading ColPali model (this may take a few minutes)...")
            
            # Check for local adapter
            adapter_path = None
            if self.model_path and os.path.exists(self.model_path):
                adapter_path = self.model_path
                logger.info(f"📂 Found ColPali adapter at: {adapter_path}")
                
                # Check for Qwen2-VL base model locally
                qwen2vl_path = Path.home() / "Desktop" / "embedmodels" / "qwen2-vl"
                if qwen2vl_path.exists():
                    logger.info(f"📂 Found Qwen2-VL base at: {qwen2vl_path}")
            
            if adapter_path:
                # colpali-engine automatically links adapter with base model
                # Set environment variable to prevent downloads
                os.environ['HF_HUB_OFFLINE'] = '1'  # Prevent HuggingFace Hub downloads
                
                logger.info(f"🔗 Loading ColPali adapter (will auto-link with Qwen2-VL base)...")
                logger.info(f"🔒 HF_HUB_OFFLINE=1 set to prevent downloads")
                
                try:
                    # Try with local_files_only first (strictest)
                    logger.info("   Trying with local_files_only=True...")
                    self.model = ColPali.from_pretrained(
                        adapter_path,
                        local_files_only=True,
                        dtype=torch.float16 if self.device == "cuda" else torch.float32,  # Use dtype instead of torch_dtype
                        device_map=self.device
                    )
                    self.processor = ColPaliProcessor.from_pretrained(
                        adapter_path,
                        local_files_only=True
                    )
                    logger.info("✅ ColPali loaded from local adapter (local_files_only=True)")
                except Exception as e1:
                    logger.warning(f"⚠️ local_files_only failed: {e1}")
                    logger.info("   Trying without local_files_only (will use HF_HUB_OFFLINE)...")
                    try:
                        # Fallback: rely on HF_HUB_OFFLINE environment variable
                        self.model = ColPali.from_pretrained(
                            adapter_path,
                            dtype=torch.float16 if self.device == "cuda" else torch.float32,  # Use dtype instead of torch_dtype
                            device_map=self.device
                        )
                        self.processor = ColPaliProcessor.from_pretrained(adapter_path)
                        logger.info("✅ ColPali loaded from local adapter (HF_HUB_OFFLINE=1)")
                    except Exception as e2:
                        logger.error(f"❌ Failed to load from local path: {e2}")
                        logger.error("   Make sure:")
                        logger.error(f"   1. ColPali adapter exists at: {adapter_path}")
                        qwen2vl_path = Path.home() / "Desktop" / "embedmodels" / "qwen2-vl"
                        logger.error(f"   2. Qwen2-VL base exists at: {qwen2vl_path}")
                        logger.warning("⚠️ ColPali model unavailable - full page image processing will be skipped")
                        self.is_loaded = False
                        return  # Don't raise, just mark as not loaded
            else:
                logger.warning("⚠️ Local ColPali adapter not found!")
                logger.warning(f"   Expected at: {self.model_path}")
                logger.warning("⚠️ ColPali model unavailable - full page image processing will be skipped")
                self.is_loaded = False
                return  # Don't raise, just mark as not loaded
            
            self.is_loaded = True
            logger.info("✅ ColPali model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load ColPali model: {e}")
            logger.warning("⚠️ ColPali model unavailable - full page image processing will be skipped")
            self.is_loaded = False
            # Don't raise - allow service to continue without ColPali
    
    def embed_page_image(self, image: Image.Image) -> np.ndarray:
        """
        Generate embedding for a single page image
        
        Returns: 1024-dim vector (compatible with Milvus)
        """
        if not self.is_loaded:
            self.load_model()
        
        try:
            # Preprocess image
            inputs = self.processor(images=[image], return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate embedding
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Extract image embedding (multi-vector -> aggregate to single vector)
                embedding = outputs.image_embeds.mean(dim=1).squeeze().cpu().numpy()
            
            # Normalize
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            
            # Ensure 1024 dimensions (ColPali outputs may vary)
            if embedding.shape[0] != 1024:
                # Project to 1024 if needed
                if embedding.shape[0] < 1024:
                    padding = np.zeros(1024 - embedding.shape[0])
                    embedding = np.concatenate([embedding, padding])
                else:
                    embedding = embedding[:1024]
            
            return embedding.astype(np.float32)
        
        except Exception as e:
            logger.error(f"❌ Failed to embed page image: {e}")
            raise
    
    def batch_embed_pages(self, images: List[Image.Image], batch_size: int = 4) -> List[np.ndarray]:
        """
        Batch process page images
        
        Args:
            images: List of PIL Images
            batch_size: Batch size (4-8 depending on GPU memory)
        
        Returns: List of 1024-dim embeddings
        """
        if not self.is_loaded:
            self.load_model()
        
        embeddings = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            try:
                # Process batch
                inputs = self.processor(images=batch, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    batch_embeddings = outputs.image_embeds.mean(dim=1).cpu().numpy()
                
                # Normalize each embedding
                for emb in batch_embeddings:
                    emb = emb / (np.linalg.norm(emb) + 1e-8)
                    # Ensure 1024 dims
                    if emb.shape[0] != 1024:
                        if emb.shape[0] < 1024:
                            padding = np.zeros(1024 - emb.shape[0])
                            emb = np.concatenate([emb, padding])
                        else:
                            emb = emb[:1024]
                    embeddings.append(emb.astype(np.float32))
                
                logger.debug(f"✅ Processed batch {i // batch_size + 1}, {len(batch)} images")
            
            except Exception as e:
                logger.error(f"❌ Batch embedding failed: {e}")
                # Fallback: process individually
                for img in batch:
                    try:
                        emb = self.embed_page_image(img)
                        embeddings.append(emb)
                    except:
                        # Add zero vector as fallback
                        embeddings.append(np.zeros(1024, dtype=np.float32))
        
        return embeddings
    
    def embed_query_for_pages(self, query: str) -> np.ndarray:
        """
        Generate query embedding for searching in pages
        
        Uses the same model space as image embeddings
        """
        if not self.is_loaded:
            self.load_model()
        
        try:
            # ColPali can encode text queries
            inputs = self.processor(text=[query], return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                embedding = outputs.text_embeds.squeeze().cpu().numpy()
            
            # Normalize and ensure 1024 dims
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            if embedding.shape[0] != 1024:
                if embedding.shape[0] < 1024:
                    padding = np.zeros(1024 - embedding.shape[0])
                    embedding = np.concatenate([embedding, padding])
                else:
                    embedding = embedding[:1024]
            
            return embedding.astype(np.float32)
        
        except Exception as e:
            logger.error(f"❌ Failed to embed query: {e}")
            # Fallback: return zero vector
            return np.zeros(1024, dtype=np.float32)

