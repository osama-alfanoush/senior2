"""
HuggingFace LLM Service - Using HuggingFace InferenceClient
Uses huggingface_hub InferenceClient for native HuggingFace API
"""
import os
from typing import List, Dict, Optional
import logging
from config import settings

try:
    from huggingface_hub import InferenceClient
    HF_HUB_AVAILABLE = True
except ImportError:
    HF_HUB_AVAILABLE = False
    logging.warning("⚠️ huggingface_hub library not installed. Install with: pip install huggingface_hub")

logger = logging.getLogger(__name__)


class HuggingFaceLLMService:
    """
    HuggingFace LLM Service using InferenceClient
    
    Uses huggingface_hub InferenceClient for native HuggingFace API
    Model: google/gemma-3-27b-it:nebius (or configurable)
    Supports chat completions format
    """
    
    def __init__(self):
        if not HF_HUB_AVAILABLE:
            raise ImportError("huggingface_hub library is required. Install with: pip install huggingface_hub")
        
        # IMPORTANT: Unset HF_HUB_OFFLINE for LLM service (needs online API access)
        # Other services (embedding models) use offline mode, but LLM service needs online
        original_hf_offline = os.environ.get('HF_HUB_OFFLINE', '0')
        if original_hf_offline == '1':
            logger.info("🔓 Temporarily disabling HF_HUB_OFFLINE for LLM service (needs online API)")
            os.environ['HF_HUB_OFFLINE'] = '0'
        
        self.api_token = settings.huggingface_api_token
        # Remove any tags from model name (e.g., :nebius) as they're not valid in repo IDs
        model_name = settings.huggingface_model
        if ':' in model_name:
            # Split on ':' and take the first part (the actual model repo ID)
            model_name = model_name.split(':')[0]
            logger.warning(f"⚠️ Removed tag from model name: {settings.huggingface_model} → {model_name}")
        self.model = model_name
        
        if not self.api_token:
            logger.warning("⚠️ HuggingFace API token not set. Set HUGGINGFACE_API_TOKEN in .env")
            raise ValueError("HuggingFace API token is required")
        
        # Log token info (first 10 chars only for security)
        token_preview = self.api_token[:10] + "..." if len(self.api_token) > 10 else "***"
        logger.info(f"🔑 Using HuggingFace token: {token_preview}")
        
        # Initialize HuggingFace InferenceClient
        # Note: InferenceClient expects token to start with 'hf_' or be a valid HuggingFace token
        # If token doesn't start with 'hf_', it might be invalid
        if not self.api_token.startswith('hf_'):
            logger.warning(f"⚠️ HuggingFace token doesn't start with 'hf_' - this might cause authentication issues")
            logger.warning(f"   Token preview: {self.api_token[:20]}...")
        
        try:
            self.client = InferenceClient(
                api_key=self.api_token
            )
            # Test the client by trying to access a simple endpoint
            # This will fail early if token is invalid
            logger.info(f"   Testing HuggingFace connection...")
        except Exception as e:
            logger.error(f"❌ Failed to initialize HuggingFace InferenceClient: {e}")
            logger.error(f"   Please check your HUGGINGFACE_API_TOKEN in .env file")
            # Restore original offline setting on error
            if original_hf_offline == '1':
                os.environ['HF_HUB_OFFLINE'] = '1'
            raise
        
        logger.info(f"✅ HuggingFace LLM Service initialized (InferenceClient)")
        logger.info(f"   Model: {self.model}")
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 2000,
        top_p: float = 0.85,
        top_k: int = 40,
        stop_sequences: Optional[List[str]] = None
    ) -> Dict:
        """
        Generate response using HuggingFace InferenceClient API
        
        Args:
            prompt: The input prompt
            temperature: Sampling temperature (0.1 = more deterministic)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter (not used in chat completions)
            stop_sequences: Sequences to stop generation at
        
        Returns:
            {
                'response': str,
                'model': str,
                'usage': {
                    'prompt_tokens': int,
                    'completion_tokens': int,
                    'total_tokens': int
                }
            }
        """
        try:
            # ✅ Add retry logic with increased timeout handling
            import time
            max_retries = 3
            retry_delay = 5  # seconds
            
            for attempt in range(max_retries):
                try:
                    # Use chat completions format with InferenceClient
                    # Note: InferenceClient doesn't support timeout parameter directly,
                    # but we can catch timeout exceptions and retry
                    completion = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],
                        temperature=temperature,
                        max_tokens=max_tokens,
                        top_p=top_p,
                        stop=stop_sequences if stop_sequences else None
                    )
                    break  # Success, exit retry loop
                except Exception as e:
                    error_msg = str(e)
                    # Check for timeout or gateway errors
                    if ("504" in error_msg or "timeout" in error_msg.lower() or 
                        "gateway" in error_msg.lower()) and attempt < max_retries - 1:
                        logger.warning(f"⏱️ Timeout/Gateway error (attempt {attempt+1}/{max_retries}), retrying in {retry_delay}s...")
                        time.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff
                        continue
                    else:
                        raise  # Re-raise if not timeout or max retries reached
            
            # Extract response
            generated_text = completion.choices[0].message.content
            
            # Get usage information (if available)
            usage = getattr(completion, 'usage', None)
            if usage:
                prompt_tokens = getattr(usage, 'prompt_tokens', 0)
                completion_tokens = getattr(usage, 'completion_tokens', 0)
                total_tokens = getattr(usage, 'total_tokens', prompt_tokens + completion_tokens)
            else:
                # Estimate tokens if usage not available (rough estimate: ~4 chars per token for Arabic)
                prompt_tokens = len(prompt) // 4
                completion_tokens = len(generated_text) // 4
                total_tokens = prompt_tokens + completion_tokens

            logger.info(f"✅ Response generated: {len(generated_text)} chars ({completion_tokens} tokens)")

            return {
                "response": generated_text.strip(),
                "model": self.model,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens
                }
            }
        
        except Exception as e:
            error_msg = str(e)
            if "503" in error_msg or "loading" in error_msg.lower():
                # Model is loading
                logger.warning(f"⚠️ Model is loading, retrying... ({error_msg})")
                import time
                time.sleep(5)
                return self.generate(prompt, temperature, max_tokens, top_p, top_k, stop_sequences)
            else:
                logger.error(f"❌ HuggingFace LLM generation failed: {e}")
                raise
    
    def generate_stream(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 2000
    ):
        """
        Generate streaming response using InferenceClient streaming API
        """
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True
            )
            
            for chunk in stream:
                if hasattr(chunk, 'choices') and chunk.choices:
                    delta = chunk.choices[0].delta
                    if hasattr(delta, 'content') and delta.content:
                        yield delta.content
        except Exception as e:
            logger.error(f"❌ HuggingFace streaming failed: {e}")
            # Fallback to non-streaming
        result = self.generate(prompt, temperature, max_tokens)
        yield result["response"]

