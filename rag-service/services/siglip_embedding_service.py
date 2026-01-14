"""
SigLIP Embedding Service - Extracted Figure Embeddings
Uses local model from Desktop/embedmodels/siglip
"""
import logging
import os
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn
    from transformers import AutoModel, AutoProcessor
    TORCH_AVAILABLE = True
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    TRANSFORMERS_AVAILABLE = False
    logging.warning("⚠️ PyTorch/Transformers not installed")

logger = logging.getLogger(__name__)

# Get model paths from environment variables with fallbacks
import os
SIGLIP_MODEL_PATH = os.getenv("SIGLIP_MODEL_PATH", str(Path.home() / "Desktop" / "embedmodels" / "siglip"))
SIGLIP_MODEL_DIR = Path(SIGLIP_MODEL_PATH)
    SIGLIP_MODEL_NAME = "google/siglip-so400m-patch14-384"

# Alternative paths to check
DESKTOP = Path.home() / "Desktop"
ALTERNATIVE_SIGLIP_PATHS = [
    SIGLIP_MODEL_DIR,
    DESKTOP / "embedmodels" / "siglip",
]

logger.info(f"🔍 Looking for SigLIP model in: {ALTERNATIVE_SIGLIP_PATHS}")


class SigLIPEmbeddingService:
    """Generate embeddings for extracted figures using SigLIP"""
    
    def __init__(
        self, 
        model_name: str = None,
        device: str = "cuda",
        use_local: bool = True
    ):
        if not TORCH_AVAILABLE or not TRANSFORMERS_AVAILABLE:
            raise ImportError("PyTorch and Transformers are required for SigLIP")
        
        self.model_name = model_name or SIGLIP_MODEL_NAME
        self.device = device if torch.cuda.is_available() else "cpu"
        self.use_local = use_local
        self.model = None
        self.processor = None
        self.projection = None  # 768 -> 1024 projection layer
        self.is_loaded = False
        
        # Determine model path - check multiple locations
        self.model_path = None

        if use_local:
            # Check all alternative paths
            for path in ALTERNATIVE_SIGLIP_PATHS:
                if path.exists():
                    self.model_path = str(path)
                    logger.info(f"✅ Found SigLIP model at: {self.model_path}")
                    break

            if not self.model_path:
                logger.warning(f"⚠️ No local SigLIP model found in any of: {ALTERNATIVE_SIGLIP_PATHS}")
                logger.warning(f"⚠️ Will attempt to use HuggingFace (downloads disabled)")
        else:
            logger.info(f"✅ Using HuggingFace SigLIP model: {self.model_name}")

        # Force offline mode
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        
        logger.info(f"✅ SigLIPEmbeddingService initialized (device: {self.device})")
    
    def load_model(self):
        """Load SigLIP model and projection layer"""
        if self.is_loaded:
            return
        
        try:
            logger.info("🔄 Loading SigLIP model (this may take a few minutes)...")
            
            if self.model_path and os.path.exists(self.model_path):
                # Load from local directory
                logger.info(f"📂 Loading from local path: {self.model_path}")
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    cache_dir=self.model_path
                )
                self.processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    cache_dir=self.model_path
                )
            else:
                # Load from HuggingFace (will download if not cached)
                logger.info(f"📥 Loading from HuggingFace: {self.model_name}")
                self.model = AutoModel.from_pretrained(self.model_name)
                self.processor = AutoProcessor.from_pretrained(self.model_name)
            
            # Move to device
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Create projection layer: 768 -> 1024 (SigLIP native is 768)
            self.projection = nn.Linear(768, 1024).to(self.device)
            # Initialize with small random weights
            nn.init.xavier_uniform_(self.projection.weight)
            nn.init.zeros_(self.projection.bias)
            
            self.is_loaded = True
            logger.info("✅ SigLIP model loaded successfully")
        
        except Exception as e:
            logger.error(f"❌ Failed to load SigLIP model: {e}")
            raise
    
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
        
        Returns: 1024-dim vector (compatible with Milvus)
        """
        if not self.is_loaded:
            self.load_model()
        
        try:
            # Preprocess image
            inputs = self.processor(
                images=[image], 
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                # Get image embedding
                outputs = self.model(**inputs)
                image_embedding = outputs.image_embeds.squeeze()  # 768-dim
                
                # If caption provided, fuse with text embedding
                if caption:
                    text_inputs = self.processor(
                        text=[caption],
                        return_tensors="pt",
                        padding=True,
                        truncation=True
                    )
                    text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                    text_outputs = self.model(**text_inputs)
                    text_embedding = text_outputs.text_embeds.squeeze()  # 768-dim
                    
                    # Weighted fusion: 0.7 image + 0.3 text
                    fused = 0.7 * image_embedding + 0.3 * text_embedding
                else:
                    fused = image_embedding
                
                # Project to 1024 dimensions
                projected = self.projection(fused.unsqueeze(0)).squeeze()
                
                # Normalize
                embedding = projected / (torch.norm(projected) + 1e-8)
                embedding = embedding.cpu().numpy()
            
            return embedding.astype(np.float32)
        
        except Exception as e:
            logger.error(f"❌ Failed to embed image: {e}")
            # Return zero vector as fallback
            return np.zeros(1024, dtype=np.float32)
    
    def embed_query_for_images(self, query: str) -> np.ndarray:
        """
        Generate query embedding for searching in images
        
        Args:
            query: Search query text
        
        Returns: 1024-dim vector
        """
        if not self.is_loaded:
            self.load_model()
        
        try:
            # Process text query
            inputs = self.processor(
                text=[query],
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                text_embedding = outputs.text_embeds.squeeze()  # 768-dim
                
                # Project to 1024 dimensions
                projected = self.projection(text_embedding.unsqueeze(0)).squeeze()
                
                # Normalize
                embedding = projected / (torch.norm(projected) + 1e-8)
                embedding = embedding.cpu().numpy()
            
            return embedding.astype(np.float32)
        
        except Exception as e:
            logger.error(f"❌ Failed to embed query: {e}")
            return np.zeros(1024, dtype=np.float32)
    
    def batch_embed_images(
        self, 
        images: List[Image.Image], 
        captions: Optional[List[str]] = None,
        batch_size: int = 16
    ) -> List[np.ndarray]:
        """
        Batch process extracted images
        
        Args:
            images: List of PIL Images
            captions: Optional list of captions (one per image)
            batch_size: Batch size (16 default, adjust based on GPU memory)
        
        Returns: List of 1024-dim embeddings
        """
        if not self.is_loaded:
            self.load_model()
        
        if captions is None:
            captions = [None] * len(images)
        
        embeddings = []
        
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            batch_captions = captions[i:i + batch_size] if captions else [None] * len(batch_images)
            
            try:
                # Process images
                image_inputs = self.processor(
                    images=batch_images,
                    return_tensors="pt"
                )
                image_inputs = {k: v.to(self.device) for k, v in image_inputs.items()}
                
                with torch.no_grad():
                    image_outputs = self.model(**image_inputs)
                    image_embeddings = image_outputs.image_embeds  # [batch_size, 768]
                    
                    # Process captions if provided
                    if any(cap for cap in batch_captions):
                        # Process captions that exist
                        valid_captions = [cap for cap in batch_captions if cap]
                        if valid_captions:
                            text_inputs = self.processor(
                                text=valid_captions,
                                return_tensors="pt",
                                padding=True,
                                truncation=True
                            )
                            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                            text_outputs = self.model(**text_inputs)
                            text_embeddings = text_outputs.text_embeds  # [len(valid_captions), 768]
                            
                            # Fuse embeddings where captions exist
                            caption_idx = 0
                            for j, caption in enumerate(batch_captions):
                                if caption:
                                    fused = 0.7 * image_embeddings[j] + 0.3 * text_embeddings[caption_idx]
                                    image_embeddings[j] = fused
                                    caption_idx += 1
                    
                    # Project all to 1024 dimensions
                    projected = self.projection(image_embeddings)  # [batch_size, 1024]
                    
                    # Normalize each embedding
                    norms = torch.norm(projected, dim=1, keepdim=True) + 1e-8
                    normalized = projected / norms
                    
                    # Convert to numpy
                    batch_embeddings_list = normalized.cpu().numpy().astype(np.float32)
                    embeddings.extend(batch_embeddings_list)
                
                logger.debug(f"✅ Processed batch {i // batch_size + 1}, {len(batch_images)} images")
            
            except Exception as e:
                logger.error(f"❌ Batch embedding failed: {e}")
                # Fallback: process individually
                for img, caption in zip(batch_images, batch_captions):
                    try:
                        emb = self.embed_image(img, caption)
                        embeddings.append(emb)
                    except:
                        embeddings.append(np.zeros(1024, dtype=np.float32))
        
        return embeddings

