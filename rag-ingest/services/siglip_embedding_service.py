"""
SigLIP Embedding Service - Extracted Figure Embeddings
Final version: Fixed dimension mismatch in caption processing
"""
import logging
import os
import time
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor
    TORCH_AVAILABLE = True
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    TRANSFORMERS_AVAILABLE = False
    logging.warning("⚠️ PyTorch/Transformers not installed")

logger = logging.getLogger(__name__)

# Local model path
DESKTOP = Path.home() / "Desktop"
SIGLIP_MODEL_DIR = DESKTOP / "embedmodels" / "siglip"
SIGLIP_MODEL_NAME = "google/siglip-so400m-patch14-384"


class SigLIPEmbeddingService:
    """Generate embeddings for extracted figures using SigLIP"""
    
    def __init__(
        self, 
        model_name: str = None,
        device: str = "cpu",  # Force CPU to avoid OOM
        use_local: bool = True
    ):
        if not TORCH_AVAILABLE or not TRANSFORMERS_AVAILABLE:
            raise ImportError("PyTorch and Transformers are required for SigLIP")
        
        self.model_name = model_name or SIGLIP_MODEL_NAME
        # Force CPU to avoid GPU OOM (6GB GPU is too small with Ollama running)
        self.device = "cpu"
        self.use_local = use_local
        self.model = None
        self.processor = None
        self.vision_projection = None  # 1152 -> 768 projection for vision
        self.text_projection = None    # Text projection if needed
        self.is_loaded = False
        
        # Determine model path
        if use_local and SIGLIP_MODEL_DIR.exists():
            self.model_path = str(SIGLIP_MODEL_DIR)
            logger.info(f"✅ Using local SigLIP model from: {self.model_path}")
        else:
            self.model_path = None
            logger.info(f"✅ Using HuggingFace SigLIP model: {self.model_name}")
        
        logger.info(f"✅ SigLIPEmbeddingService initialized (device: {self.device})")
    
    def load_model(self):
        """Load SigLIP model and projection layers"""
        if self.is_loaded:
            return
        
        try:
            logger.info("🔄 Loading SigLIP model (this may take a few minutes)...")
            logger.info("🖥️ Using CPU for SigLIP (avoid GPU OOM with Ollama)")
            
            if self.model_path and os.path.exists(self.model_path):
                # Load from local directory
                logger.info(f"📂 Loading from local path: {self.model_path}")
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    cache_dir=self.model_path,
                    torch_dtype=torch.float32  # Always float32 for CPU
                )
                self.processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    cache_dir=self.model_path
                )
            else:
                # Load from HuggingFace
                logger.info(f"📥 Loading from HuggingFace: {self.model_name}")
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float32
                )
                self.processor = AutoProcessor.from_pretrained(self.model_name)
            
            # Move to CPU
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Get actual dimensions from model config
            if hasattr(self.model.config, 'vision_config'):
                self.vision_dim = self.model.config.vision_config.hidden_size  # Usually 1152
            else:
                self.vision_dim = 1152  # Default for SigLIP
            
            if hasattr(self.model.config, 'text_config'):
                self.text_dim = self.model.config.text_config.hidden_size  # Usually 768
            else:
                self.text_dim = 768  # Default
            
            self.target_dim = 768  # Target dimension for Milvus
            
            logger.info(f"📐 Model dimensions: vision={self.vision_dim}, text={self.text_dim}, target={self.target_dim}")
            
            # Create vision projection layer if needed
            if self.vision_dim != self.target_dim:
                self.vision_projection = nn.Linear(self.vision_dim, self.target_dim).to(self.device)
                nn.init.xavier_uniform_(self.vision_projection.weight)
                nn.init.zeros_(self.vision_projection.bias)
                logger.info(f"✅ Created vision projection: {self.vision_dim} → {self.target_dim}")
            else:
                self.vision_projection = None
                logger.info(f"✅ No vision projection needed: vision_dim == target_dim ({self.vision_dim})")
            
            # Create text projection layer if needed
            if self.text_dim != self.target_dim:
                self.text_projection = nn.Linear(self.text_dim, self.target_dim).to(self.device)
                nn.init.xavier_uniform_(self.text_projection.weight)
                nn.init.zeros_(self.text_projection.bias)
                logger.info(f"✅ Created text projection: {self.text_dim} → {self.target_dim}")
            else:
                self.text_projection = None
                logger.info(f"✅ No text projection needed: text_dim == target_dim ({self.text_dim})")
            
            self.is_loaded = True
            logger.info(f"✅ SigLIP model loaded successfully on {self.device}")
        
        except Exception as e:
            logger.error(f"❌ Failed to load SigLIP model: {e}")
            logger.warning("⚠️ SigLIP model unavailable - extracted figure processing will be skipped")
            self.is_loaded = False
    
    def _get_text_embedding(self, text_inputs: Dict) -> torch.Tensor:
        """Extract text embedding and ensure correct dimension"""
        if hasattr(self.model, 'text_model'):
            text_outputs = self.model.text_model(**text_inputs)
            if hasattr(text_outputs, 'pooler_output') and text_outputs.pooler_output is not None:
                text_embedding = text_outputs.pooler_output
            else:
                text_embedding = text_outputs.last_hidden_state.mean(dim=1)
        else:
            text_embedding = self.model.get_text_features(**text_inputs)
        
        # Project to target dimension if needed
        if self.text_projection is not None:
            text_embedding = self.text_projection(text_embedding)
        
        return text_embedding
    
    def _get_vision_embedding(self, image_inputs: Dict) -> torch.Tensor:
        """Extract vision embedding and ensure correct dimension"""
        if hasattr(self.model, 'vision_model'):
            vision_outputs = self.model.vision_model(**image_inputs)
            if hasattr(vision_outputs, 'pooler_output') and vision_outputs.pooler_output is not None:
                vision_embedding = vision_outputs.pooler_output
            else:
                vision_embedding = vision_outputs.last_hidden_state.mean(dim=1)
        else:
            vision_embedding = self.model.get_image_features(**image_inputs)
        
        # Project to target dimension if needed
        if self.vision_projection is not None:
            vision_embedding = self.vision_projection(vision_embedding)
        
        return vision_embedding
    
    def embed_image(
        self, 
        image: Image.Image, 
        caption: Optional[str] = None
    ) -> np.ndarray:
        """
        Generate embedding for an extracted figure
        
        Args:
            image: PIL Image
            caption: Optional caption text (improves accuracy)
        
        Returns: 768-dim vector (compatible with Milvus)
        """
        if not self.is_loaded:
            self.load_model()
        
        if not self.is_loaded:
            logger.error("❌ SigLIP model not loaded - cannot embed image")
            return np.zeros(self.target_dim, dtype=np.float32)
        
        try:
            # Process image
            inputs = self.processor(
                images=[image],
                return_tensors="pt"
            )
            # Filter to image-only keys
            image_inputs = {k: v.to(self.device) for k, v in inputs.items() if k in ['pixel_values', 'pixel_mask']}
            
            with torch.no_grad():
                # Get vision embedding (already projected to target_dim)
                vision_embedding = self._get_vision_embedding(image_inputs).squeeze()
                
                # If caption provided, fuse with text embedding
                if caption:
                    try:
                        text_inputs = self.processor(
                            text=[caption],
                            return_tensors="pt",
                            padding=True,
                            truncation=True
                        )
                        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                        
                        # Get text embedding (already projected to target_dim)
                        text_embedding = self._get_text_embedding(text_inputs).squeeze()
                        
                        # Both are now target_dim (768), safe to combine
                        fused_embedding = 0.7 * vision_embedding + 0.3 * text_embedding
                    except Exception as text_err:
                        logger.warning(f"⚠️ Failed to process caption, using image only: {text_err}")
                        fused_embedding = vision_embedding
                else:
                    fused_embedding = vision_embedding
                
                # Normalize
                embedding = F.normalize(fused_embedding.unsqueeze(0), p=2, dim=1).squeeze()
                embedding = embedding.cpu().numpy()
            
            # Ensure correct dimension (should already be correct)
            if embedding.shape[0] != self.target_dim:
                logger.warning(f"⚠️ Embedding dimension mismatch: {embedding.shape[0]} != {self.target_dim}, fixing...")
                if embedding.shape[0] < self.target_dim:
                    padding = np.zeros(self.target_dim - embedding.shape[0])
                    embedding = np.concatenate([embedding, padding])
                else:
                    embedding = embedding[:self.target_dim]
            
            return embedding.astype(np.float32)
        
        except Exception as e:
            logger.error(f"❌ Failed to embed image: {e}", exc_info=True)
            return np.zeros(self.target_dim, dtype=np.float32)
    
    def embed_query_for_images(self, query: str) -> np.ndarray:
        """
        Generate query embedding for searching in images
        
        Args:
            query: Search query text
        
        Returns: 768-dim vector
        """
        if not self.is_loaded:
            self.load_model()
        
        try:
            inputs = self.processor(
                text=[query],
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                # Get text embedding (already projected to target_dim)
                embedding = self._get_text_embedding(inputs).squeeze()
                
                # Normalize
                embedding = F.normalize(embedding.unsqueeze(0), p=2, dim=1).squeeze()
                embedding = embedding.cpu().numpy()
            
            return embedding.astype(np.float32)
        
        except Exception as e:
            logger.error(f"❌ Failed to embed query: {e}")
            return np.zeros(self.target_dim, dtype=np.float32)
    
    def batch_embed_images(
        self, 
        images: List[Image.Image], 
        captions: Optional[List[str]] = None,
        batch_size: int = 4  # Smaller batch for CPU
    ) -> List[np.ndarray]:
        """
        Batch process extracted images
        
        Args:
            images: List of PIL Images
            captions: Optional list of captions (one per image)
            batch_size: Batch size (4 default for CPU)
        
        Returns: List of 768-dim embeddings
        """
        if not self.is_loaded:
            self.load_model()
        
        if not self.is_loaded:
            logger.error("❌ SigLIP model not loaded - cannot process images")
            return [np.zeros(self.target_dim, dtype=np.float32) for _ in images]
        
        if captions is None:
            captions = [None] * len(images)
        
        embeddings = []
        total_batches = (len(images) + batch_size - 1) // batch_size
        
        logger.info(f"🔄 Processing {len(images)} images in {total_batches} batches (batch_size={batch_size})")
        
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            batch_captions = captions[i:i + batch_size]
            batch_num = i // batch_size + 1
            
            try:
                # Process images
                image_inputs = self.processor(
                    images=batch_images,
                    return_tensors="pt"
                )
                image_inputs = {k: v.to(self.device) for k, v in image_inputs.items() if k in ['pixel_values', 'pixel_mask']}
                
                with torch.no_grad():
                    # Get vision embeddings (already projected to target_dim)
                    vision_embeddings = self._get_vision_embedding(image_inputs)
                    
                    # Process captions if provided
                    if any(cap for cap in batch_captions):
                        valid_captions = [cap if cap else "" for cap in batch_captions]
                        
                        try:
                            text_inputs = self.processor(
                                text=valid_captions,
                                return_tensors="pt",
                                padding=True,
                                truncation=True
                            )
                            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                            
                            # Get text embeddings (already projected to target_dim)
                            text_embeddings = self._get_text_embedding(text_inputs)
                            
                            # Verify dimensions match before fusion
                            if vision_embeddings.shape[1] != text_embeddings.shape[1]:
                                logger.error(f"❌ Dimension mismatch: vision={vision_embeddings.shape[1]}, text={text_embeddings.shape[1]}")
                                raise ValueError(f"Dimension mismatch after projection: {vision_embeddings.shape[1]} != {text_embeddings.shape[1]}")
                            
                            # Fuse: 0.7 image + 0.3 text (both are target_dim now)
                            fused_embeddings = 0.7 * vision_embeddings + 0.3 * text_embeddings
                        except Exception as text_err:
                            logger.warning(f"⚠️ Caption processing failed in batch {batch_num}, using image only: {text_err}")
                            fused_embeddings = vision_embeddings
                    else:
                        fused_embeddings = vision_embeddings
                    
                    # Normalize
                    normalized = F.normalize(fused_embeddings, p=2, dim=1)
                    batch_embeddings = normalized.cpu().numpy().astype(np.float32)
                    
                    embeddings.extend(batch_embeddings)
                
                if batch_num % 5 == 0 or batch_num == total_batches:
                    logger.info(f"   ✅ Processed batch {batch_num}/{total_batches} ({len(embeddings)}/{len(images)} images)")
            
            except Exception as e:
                logger.error(f"❌ Batch {batch_num} failed: {e}")
                # Fallback: process individually
                for img, caption in zip(batch_images, batch_captions):
                    try:
                        emb = self.embed_image(img, caption)
                        embeddings.append(emb)
                    except Exception as emb_err:
                        logger.error(f"❌ Individual embedding failed: {emb_err}")
                        embeddings.append(np.zeros(self.target_dim, dtype=np.float32))
        
        logger.info(f"✅ Completed: {len(embeddings)} embeddings generated")
        return embeddings


# Global instance
_siglip_service: Optional[SigLIPEmbeddingService] = None


def get_siglip_embedding_service() -> SigLIPEmbeddingService:
    """Get or create global SigLIP service instance"""
    global _siglip_service
    if _siglip_service is None:
        _siglip_service = SigLIPEmbeddingService()
    return _siglip_service
