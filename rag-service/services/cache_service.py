from typing import Dict, Optional
import hashlib
import json
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class CacheService:
    """In-memory cache for frequent queries"""
    
    def __init__(self, ttl_minutes: int = 60):
        self.cache = {}
        self.ttl = timedelta(minutes=ttl_minutes)
        logger.info(f"✅ Cache service initialized (TTL={ttl_minutes}min)")
    
    def get(
        self, 
        question: str, 
        course_id: int,
        file_id: Optional[int] = None,
        rewrite_strategy: Optional[str] = None,
        use_hybrid: bool = True,
        include_images: Optional[bool] = None,
        use_self_reflection: bool = True
    ) -> Optional[Dict]:
        """Get cached result with all relevant parameters"""
        key = self._generate_key(
            question, course_id, file_id, rewrite_strategy, 
            use_hybrid, include_images, use_self_reflection
        )
        
        if key in self.cache:
            entry = self.cache[key]
            if datetime.now() - entry["timestamp"] < self.ttl:
                logger.info("✅ Cache HIT")
                result = entry["result"].copy()
                # Ensure required fields exist (for backwards compatibility with old cache entries)
                if "model" not in result:
                    result["model"] = "cached"
                if "total_tokens" not in result:
                    result["total_tokens"] = 0
                return result
            else:
                del self.cache[key]
        
        logger.info("⚠️ Cache MISS")
        return None
    
    def set(
        self, 
        question: str, 
        course_id: int, 
        result: Dict,
        file_id: Optional[int] = None,
        rewrite_strategy: Optional[str] = None,
        use_hybrid: bool = True,
        include_images: Optional[bool] = None,
        use_self_reflection: bool = True
    ):
        """Cache result with all relevant parameters"""
        key = self._generate_key(
            question, course_id, file_id, rewrite_strategy,
            use_hybrid, include_images, use_self_reflection
        )
        self.cache[key] = {
            "result": result,
            "timestamp": datetime.now()
        }
        logger.info(f"✅ Cached result (total: {len(self.cache)})")
    
    def _generate_key(
        self, 
        question: str, 
        course_id: int,
        file_id: Optional[int] = None,
        rewrite_strategy: Optional[str] = None,
        use_hybrid: bool = True,
        include_images: Optional[bool] = None,
        use_self_reflection: bool = True
    ) -> str:
        """Generate cache key including all relevant parameters"""
        data = f"{question}:{course_id}:{file_id}:{rewrite_strategy}:{use_hybrid}:{include_images}:{use_self_reflection}"
        return hashlib.md5(data.encode()).hexdigest()
    
    def clear(self):
        """Clear cache"""
        self.cache.clear()
        logger.info("🗑️ Cache cleared")
    
    def _get_timestamp(self) -> str:
        """Get current timestamp as string"""
        return datetime.now().isoformat()
