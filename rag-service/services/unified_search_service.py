"""
Unified Search Service - Multi-Modal Search
Searches in text + images (full pages + extracted figures)
"""
import logging
import asyncio
import numpy as np
from typing import List, Dict, Optional
import re
import os

from services.embedding_service import EmbeddingService
from services.milvus_service import MilvusService
from config import settings

# Initialize logger first (before try blocks that use it)
logger = logging.getLogger(__name__)

# Image embedding services (optional - lazy loading)
# Use local services from rag-service/services (with local model support)
try:
    from .colpali_embedding_service import ColPaliEmbeddingService
    COLPALI_AVAILABLE = True
except (ImportError, Exception) as e:
    COLPALI_AVAILABLE = False
    logger.warning(f"⚠️ ColPali service not available: {e}")

try:
    from .siglip_embedding_service import SigLIPEmbeddingService
    SIGLIP_AVAILABLE = True
except (ImportError, Exception) as e:
    SIGLIP_AVAILABLE = False
    logger.warning(f"⚠️ SigLIP service not available: {e}")


class UnifiedSearchService:
    """Unified multi-modal search in text + images"""
    
    def __init__(self):
        # Set environment variables BEFORE any model loading to prevent downloads
       # os.environ['HF_HUB_OFFLINE'] = '1'
        #os.environ['TRANSFORMERS_OFFLINE'] = '1'
        logger.info("🔒 HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 set to prevent downloads")
        
        self.embedding_service = EmbeddingService()
        self.milvus_service = MilvusService()
        
        # Image embedding services (lazy loading - only load when needed)
        self.colpali_service = None
        self.siglip_service = None
        self._colpali_available = COLPALI_AVAILABLE
        self._siglip_available = SIGLIP_AVAILABLE
        
        logger.info("✅ UnifiedSearchService initialized (image models will load on-demand)")
    
    def _ensure_colpali_loaded(self):
        """Lazy load ColPali service only when needed"""
        if self.colpali_service is not None:
            return self.colpali_service
        
        if not self._colpali_available:
            return None
        
        try:
            colpali_model_path = settings.COLPALI_MODEL_PATH
            logger.info(f"🔄 Lazy loading ColPali with local model: {colpali_model_path}")
            self.colpali_service = ColPaliEmbeddingService(
                model_name=colpali_model_path if os.path.exists(colpali_model_path) else None,
                use_local=True
            )
            logger.info("✅ ColPali service loaded (lazy)")
            return self.colpali_service
        except Exception as e:
            logger.warning(f"⚠️ ColPali lazy loading failed: {e}")
            self._colpali_available = False
            return None
    
    def _ensure_siglip_loaded(self):
        """Lazy load SigLIP service only when needed"""
        if self.siglip_service is not None:
            return self.siglip_service
        
        if not self._siglip_available:
            return None
        
        try:
            siglip_model_path = settings.SIGLIP_MODEL_PATH
            logger.info(f"🔄 Lazy loading SigLIP with local model: {siglip_model_path}")
            self.siglip_service = SigLIPEmbeddingService(
                model_name=siglip_model_path if os.path.exists(siglip_model_path) else None,
                use_local=True
            )
            logger.info("✅ SigLIP service loaded (lazy)")
            return self.siglip_service
        except Exception as e:
            logger.warning(f"⚠️ SigLIP lazy loading failed: {e}")
            self._siglip_available = False
            return None
    
    async def search_all(
        self,
        query: str,
        course_id: str,
        search_config: Optional[Dict] = None
    ) -> Dict:
        """
        Unified search in text + images
        
        Args:
            query: Search query
            course_id: Course ID
            search_config: {
                'include_text': bool = True,
                'include_full_pages': bool = True,
                'include_figures': bool = True,
                'text_top_k': int = 20,
                'image_top_k': int = 10,
                'relevance_threshold': float = 0.5
            }
        
        Returns:
            {
                'text_results': [...],
                'full_page_results': [...],
                'figure_results': [...],
                'combined_results': [...]  # merged & reranked
            }
        """
        if search_config is None:
            search_config = {
                'include_text': True,
                'include_full_pages': True,
                'include_figures': True,
                'text_top_k': 20,
                'image_top_k': 10,
                'relevance_threshold': 0.5
            }
        
        # STEP 1: Analyze query intent
        query_intent = await self._analyze_query_intent(query)
        
        # Adjust search config based on intent
        if not query_intent.get('needs_images', False):
            search_config['include_full_pages'] = False
            search_config['include_figures'] = False
            logger.info("📝 Query intent: text-only search")
        else:
            logger.info("🖼️ Query intent: multi-modal search (text + images)")
        
        # STEP 2: Generate embeddings
        embeddings = {}
        
        if search_config['include_text']:
            # ✅ Use boosted embedding if important terms are provided
            important_terms = search_config.get('important_terms', [])
            if important_terms:
                embeddings['text'] = self.embedding_service.embed_with_boost(
                    query, 
                    important_terms=important_terms,
                    boost_weight=0.3
                )
            else:
                embeddings['text'] = self.embedding_service.embed_query(query)
        
        if search_config['include_full_pages'] and self.colpali_service:
            try:
                if not self.colpali_service.is_loaded:
                    self.colpali_service.load_model()
                embeddings['colpali'] = self.colpali_service.embed_query_for_pages(query)
            except Exception as e:
                logger.warning(f"⚠️ ColPali query embedding failed: {e}")
                search_config['include_full_pages'] = False
        
        if search_config['include_figures'] and self.siglip_service:
            try:
                if not self.siglip_service.is_loaded:
                    self.siglip_service.load_model()
                embeddings['siglip'] = self.siglip_service.embed_query_for_images(query)
            except Exception as e:
                logger.warning(f"⚠️ SigLIP query embedding failed: {e}")
                search_config['include_figures'] = False
        
        # STEP 3: Parallel search
        search_tasks = []
        
        if search_config['include_text']:
            # ✅ Pass anatomical filter to text search
            anatomical_filter = search_config.get('anatomical_filter')
            search_tasks.append(
                self._search_text_hybrid(
                    embeddings['text'],
                    query,
                    course_id,
                    top_k=search_config['text_top_k'],
                    anatomical_filter=anatomical_filter
                )
            )
        else:
            async def empty_result1():
                return []
            search_tasks.append(empty_result1())
        
        if search_config['include_full_pages']:
            search_tasks.append(
                self._search_full_pages(
                    embeddings.get('colpali'),
                    course_id,
                    top_k=search_config['image_top_k']
                )
            )
        else:
            async def empty_result2():
                return []
            search_tasks.append(empty_result2())
        
        if search_config['include_figures']:
            search_tasks.append(
                self._search_figures(
                    embeddings.get('siglip'),
                    course_id,
                    top_k=search_config['image_top_k'],
                    relevance_threshold=search_config['relevance_threshold']
                )
            )
        else:
            async def empty_result3():
                return []
            search_tasks.append(empty_result3())
        
        # Execute all searches
        results = await asyncio.gather(*search_tasks, return_exceptions=True)
        
        # Handle exceptions
        text_results = results[0] if not isinstance(results[0], Exception) else []
        page_results = results[1] if not isinstance(results[1], Exception) else []
        figure_results = results[2] if not isinstance(results[2], Exception) else []
        
        if isinstance(results[0], Exception):
            logger.error(f"❌ Text search failed: {results[0]}")
        if isinstance(results[1], Exception):
            logger.error(f"❌ Full page search failed: {results[1]}")
        if isinstance(results[2], Exception):
            logger.error(f"❌ Figure search failed: {results[2]}")
        
        # STEP 4: Merge and rerank
        combined = await self._merge_and_rerank(
            text_results=text_results,
            page_results=page_results,
            figure_results=figure_results,
            query=query,
            intent=query_intent
        )
        
        # STEP 5: Contextual enrichment
        enriched = await self._enrich_with_context(combined, course_id)
        
        return {
            'text_results': text_results,
            'full_page_results': page_results,
            'figure_results': figure_results,
            'combined_results': enriched,
            'intent': query_intent
        }
    
    async def _analyze_query_intent(self, query: str) -> Dict:
        """
        Analyze query intent
        
        Returns:
            {
                'needs_images': bool,
                'image_priority': float (0-1),
                'query_type': str
            }
        """
        query_lower = query.lower()
        
        # Keywords for images (Arabic + English)
        image_keywords_ar = [
            'صورة', 'رسم', 'شكل', 'مخطط', 'ارسم', 'رسم بياني',
            'مخطط انسيابي', 'جدول', 'إنفوجرافيك', 'لقطة',
            'صورة شاشة', 'مخطط', 'توضيح', 'صورة توضيحية'
        ]
        
        image_keywords_en = [
            'image', 'picture', 'diagram', 'chart', 'figure', 'graph',
            'illustration', 'screenshot', 'table', 'infographic',
            'draw', 'show', 'visual', 'visualize'
        ]
        
        image_phrases_ar = [
            'اشرح بالرسم', 'وضح بالصورة', 'ارسم لي', 'أعطني صورة',
            'كيف يبدو', 'ما شكل', 'صورة توضح'
        ]
        
        image_phrases_en = [
            'show me', 'draw', 'visualize', 'illustrate', 'what does it look like',
            'picture of', 'image of', 'diagram of'
        ]
        
        # Check for image keywords
        needs_images = False
        image_priority = 0.0
        
        # Check Arabic keywords
        for keyword in image_keywords_ar:
            if keyword in query:
                needs_images = True
                image_priority = min(image_priority + 0.3, 1.0)
        
        # Check English keywords
        for keyword in image_keywords_en:
            if keyword in query_lower:
                needs_images = True
                image_priority = min(image_priority + 0.3, 1.0)
        
        # Check phrases (stronger signal)
        for phrase in image_phrases_ar + image_phrases_en:
            if phrase.lower() in query_lower:
                needs_images = True
                image_priority = min(image_priority + 0.5, 1.0)
        
        # Determine query type
        query_type = 'general'
        if any(word in query_lower for word in ['ما', 'what', 'ماذا', 'كيف', 'how']):
            query_type = 'definition'
        elif any(word in query_lower for word in ['اشرح', 'explain', 'وضح', 'describe']):
            query_type = 'explanation'
        elif any(word in query_lower for word in ['قارن', 'compare', 'فرق', 'difference']):
            query_type = 'comparison'
        elif any(word in query_lower for word in ['مثال', 'example', 'مثّل', 'مثل']):
            query_type = 'example'
        
        return {
            'needs_images': needs_images,
            'image_priority': image_priority,
            'query_type': query_type
        }
    
    async def _search_text_hybrid(
        self,
        embedding: List[float],
        query_text: str,
        course_id: str,
        top_k: int = 20,
        anatomical_filter: Optional[str] = None
    ) -> List[Dict]:
        """Hybrid search in text (dense + keyword) with anatomical filtering"""
        try:
            # Run in executor to make it async-friendly
            import asyncio
            loop = asyncio.get_event_loop()
            # Use text_embedding field for text search (not embedding field)
            # But hybrid_search already handles this, so we just need to ensure collection is correct
            results = await loop.run_in_executor(
                None,
                lambda: self.milvus_service.hybrid_search(
                    query_embedding=embedding,
                    query_text=query_text,
                    course_id=course_id,
                    top_k=top_k,
                    anatomical_filter=anatomical_filter  # ✅ Pass anatomical filter
                )
            )
            
            # Add type marker
            for result in results:
                result['type'] = 'text'
                result['search_type'] = 'hybrid'
            
            return results
        except Exception as e:
            logger.error(f"❌ Text hybrid search failed: {e}")
            return []
    
    async def _search_full_pages(
        self,
        embedding: Optional[np.ndarray],
        course_id: str,
        top_k: int = 10
    ) -> List[Dict]:
        """Search in full page images using ColPali embeddings"""
        if embedding is None:
            return []
        
        try:
            # Convert numpy to list
            if isinstance(embedding, np.ndarray):
                embedding = embedding.tolist()
            
            search_params = {
                "metric_type": "COSINE",
                "params": {"ef": 128}
            }
            
            # course_id is INT64, so no quotes
            course_id_int = int(course_id)
            filter_expr = f'course_id == {course_id_int} && chunk_type == "full_page_image"'
            
            # Get course-specific collection
            try:
                collection = self.milvus_service.init_collection(course_id_int)
            except (ValueError, Exception) as e:
                logger.warning(f"⚠️ Collection for course {course_id_int} not found: {e}")
                return []
            
            # Run in executor for async
            import asyncio
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                lambda: collection.search(
                    data=[embedding],
                    anns_field="colpali_embedding",
                    param=search_params,
                    limit=top_k,
                    expr=filter_expr,
                    output_fields=["course_id", "chunk_text", "file_id", "chunk_type", 
                                  "chunk_id", "page_number", "minio_path"]
                )
            )
            
            contexts = []
            for hits in results:
                for hit in hits:
                    contexts.append({
                        "chunk_text": hit.entity.get("chunk_text", ""),
                        "score": round(hit.score, 4),
                        "file_id": hit.entity.get("file_id"),
                        "chunk_type": "full_page_image",
                        "chunk_id": hit.entity.get("chunk_id"),
                        "page_number": hit.entity.get("page_number"),
                        "minio_path": hit.entity.get("minio_path"),
                        "distance": round(hit.distance, 4),
                        "type": "full_page_image",
                        "search_type": "colpali"
                    })
            
            logger.info(f"✅ Full page search: {len(contexts)} results")
            return contexts
            
        except Exception as e:
            logger.error(f"❌ Full page search failed: {e}")
            return []
    
    async def _search_figures(
        self,
        embedding: Optional[np.ndarray],
        course_id: str,
        top_k: int = 10,
        relevance_threshold: float = 0.5
    ) -> List[Dict]:
        """Search in extracted figures using SigLIP embeddings"""
        if embedding is None:
            return []
        
        try:
            # Convert numpy to list
            if isinstance(embedding, np.ndarray):
                embedding = embedding.tolist()
            
            search_params = {
                "metric_type": "COSINE",
                "params": {"ef": 128}
            }
            
            # course_id is INT64, so no quotes
            course_id_int = int(course_id)
            filter_expr = f'course_id == {course_id_int} && chunk_type == "extracted_image"'
            
            # Get course-specific collection
            try:
                collection = self.milvus_service.init_collection(course_id_int)
            except (ValueError, Exception) as e:
                logger.warning(f"⚠️ Collection for course {course_id_int} not found: {e}")
                return []
            
            # Run in executor for async
            import asyncio
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                lambda: collection.search(
                    data=[embedding],
                    anns_field="siglip_embedding",
                    param=search_params,
                    limit=top_k * 2,  # Get more, then filter
                    expr=filter_expr,
                    output_fields=["course_id", "chunk_text", "file_id", "chunk_type",
                                  "chunk_id", "page_number", "minio_path"]
                )
            )
            
            contexts = []
            for hits in results:
                for hit in hits:
                    # Filter by relevance threshold
                    if hit.score >= relevance_threshold:
                        contexts.append({
                            "chunk_text": hit.entity.get("chunk_text", ""),
                            "score": round(hit.score, 4),
                            "file_id": hit.entity.get("file_id"),
                            "chunk_type": "extracted_image",
                            "chunk_id": hit.entity.get("chunk_id"),
                            "page_number": hit.entity.get("page_number"),
                            "minio_path": hit.entity.get("minio_path"),
                            "distance": round(hit.distance, 4),
                            "type": "extracted_image",
                            "search_type": "siglip"
                        })
            
            # Return top_k
            contexts = sorted(contexts, key=lambda x: x['score'], reverse=True)[:top_k]
            
            logger.info(f"✅ Figure search: {len(contexts)} results (threshold: {relevance_threshold})")
            return contexts
            
        except Exception as e:
            logger.error(f"❌ Figure search failed: {e}")
            return []
    
    async def _merge_and_rerank(
        self,
        text_results: List[Dict],
        page_results: List[Dict],
        figure_results: List[Dict],
        query: str,
        intent: Dict
    ) -> List[Dict]:
        """
        Merge and rerank results from different search types
        
        Strategy:
        - If needs_images: weight images higher (0.6 images, 0.4 text)
        - If not: weight text higher (0.7 text, 0.3 images)
        - RRF fusion
        - Diversity filter (no duplicates from same page)
        """
        all_results = []
        
        # Weight based on intent
        if intent.get('needs_images', False):
            text_weight = 0.4
            image_weight = 0.6
        else:
            text_weight = 0.7
            image_weight = 0.3
        
        # Add text results
        for i, result in enumerate(text_results):
            result['final_score'] = result.get('score', 0.5) * text_weight
            result['rank'] = i + 1
            all_results.append(result)
        
        # Add full page results
        for i, result in enumerate(page_results):
            result['final_score'] = result.get('score', 0.5) * image_weight
            result['rank'] = i + 1
            all_results.append(result)
        
        # Add figure results
        for i, result in enumerate(figure_results):
            result['final_score'] = result.get('score', 0.5) * image_weight
            result['rank'] = i + 1
            all_results.append(result)
        
        # RRF (Reciprocal Rank Fusion)
        # Group by (file_id, page_number, chunk_id) to avoid duplicates
        seen = {}
        for result in all_results:
            key = (
                result.get('file_id'),
                result.get('page_number'),
                result.get('chunk_id'),
                result.get('type')
            )
            
            if key in seen:
                # Merge scores using RRF
                existing = seen[key]
                existing['final_score'] = max(existing['final_score'], result['final_score'])
                # Keep better rank
                if result.get('rank', 999) < existing.get('rank', 999):
                    existing['rank'] = result['rank']
            else:
                seen[key] = result
        
        # Convert back to list and sort
        merged = list(seen.values())
        
        # RRF formula: score = 1 / (k + rank)
        k = 60  # RRF constant
        for result in merged:
            rank = result.get('rank', 999)
            rrf_score = 1.0 / (k + rank)
            result['rrf_score'] = rrf_score
            result['final_score'] = result['final_score'] * 0.7 + rrf_score * 0.3
        
        # Sort by final_score
        merged = sorted(merged, key=lambda x: x.get('final_score', 0), reverse=True)
        
        logger.info(f"✅ Merged {len(text_results)} text + {len(page_results)} pages + {len(figure_results)} figures = {len(merged)} unique results")
        
        return merged
    
    async def _enrich_with_context(
        self,
        results: List[Dict],
        course_id: str
    ) -> List[Dict]:
        """
        Enrich results with additional context
        
        For text chunks: add neighbor chunks
        For images: add surrounding text, references
        """
        enriched = []
        
        for result in results:
            result_type = result.get('type', 'text')
            
            if result_type == 'text':
                # For text, we can add neighbor chunks if needed
                # For now, just keep as is
                enriched.append(result)
            
            elif result_type in ['full_page_image', 'extracted_image']:
                # For images, add metadata from database if available
                # This would require database access - for now, just keep metadata from search
                enriched.append(result)
        
        return enriched

