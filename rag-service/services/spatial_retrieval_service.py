"""
Spatial-Aware Retrieval Service
Leverages spatial linking metadata from PDF service to automatically retrieve related images
"""

import logging
from typing import List, Dict, Optional
from pymilvus import Collection

logger = logging.getLogger(__name__)


class SpatialRetrievalService:
    """Leverage spatial linking from PDF service for automatic image retrieval"""
    
    def __init__(self, milvus_service):
        """
        Initialize spatial retrieval service
        
        Args:
            milvus_service: MilvusService instance for querying
        """
        self.milvus_service = milvus_service
        logger.info("✅ SpatialRetrievalService initialized")
    
    async def retrieve_with_spatial_context(
        self, 
        text_results: List[Dict],
        include_nearby_images: bool = True
    ) -> List[Dict]:
        """
        Enrich text results with spatially-linked images
        
        Args:
            text_results: List of text chunks from Milvus
            include_nearby_images: Auto-fetch nearby images
        
        Returns:
            Enriched results with linked images
        """
        if not text_results:
            return []
        
        enriched = []
        total_images_fetched = 0
        
        for text_chunk in text_results:
            chunk_data = dict(text_chunk)
            
            # Check if this chunk has nearby images (from PDF service metadata)
            has_images = chunk_data.get('has_images', False)
            image_ids_str = chunk_data.get('image_ids', '')
            
            if has_images and include_nearby_images and image_ids_str:
                # Parse comma-separated IDs
                try:
                    img_id_list = [int(id.strip()) for id in image_ids_str.split(',') if id.strip()]
                    
                    if img_id_list:
                        # Fetch these images from Milvus by chunk_id
                        linked_images = await self._fetch_images_by_ids(
                            img_id_list, 
                            chunk_data.get('course_id'),
                            chunk_data.get('file_id')
                        )
                        
                        if linked_images:
                            chunk_data['linked_images'] = linked_images
                            chunk_data['spatial_enrichment'] = True
                            total_images_fetched += len(linked_images)
                            
                            logger.debug(
                                f"✨ Spatially enriched chunk {chunk_data.get('chunk_id')} "
                                f"with {len(linked_images)} nearby images"
                            )
                except (ValueError, Exception) as e:
                    logger.warning(f"⚠️ Failed to parse image_ids for chunk {chunk_data.get('chunk_id')}: {e}")
            
            enriched.append(chunk_data)
        
        if total_images_fetched > 0:
            logger.info(f"🔗 Spatial enrichment: Added {total_images_fetched} linked images to {len(enriched)} chunks")
        
        return enriched
    
    async def _fetch_images_by_ids(
        self, 
        image_ids: List[int], 
        course_id: Optional[int],
        file_id: Optional[int] = None
    ) -> List[Dict]:
        """
        Fetch specific images from Milvus by their chunk_ids
        
        Args:
            image_ids: List of image chunk IDs
            course_id: Course ID
            file_id: Optional file ID filter
        
        Returns:
            List of image chunks
        """
        if not image_ids or not course_id:
            return []
        
        try:
            # Limit to 10 images per chunk to avoid performance issues
            image_ids = image_ids[:10]
            
            # Get course collection
            collection = self.milvus_service.init_collection(course_id)
            
            # Build filter for specific chunk_ids
            id_conditions = " || ".join([f'chunk_id == {img_id}' for img_id in image_ids])
            
            # Build full expression
            file_filter = f' && file_id == {file_id}' if file_id else ''
            filter_expr = f'({id_conditions}) && chunk_type == "extracted_image"{file_filter}'
            
            logger.debug(f"   🔍 Querying Milvus for images: {filter_expr}")
            
            # Query Milvus
            import asyncio
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                lambda: collection.query(
                    expr=filter_expr,
                    output_fields=[
                        "chunk_id", "file_id", "page_number", "minio_path", 
                        "chunk_text", "chunk_type", "course_id"
                    ],
                    limit=len(image_ids)
                )
            )
            
            # Convert to dict format
            images = []
            for result in results:
                images.append({
                    "chunk_id": result.get("chunk_id"),
                    "file_id": result.get("file_id"),
                    "page_number": result.get("page_number"),
                    "minio_path": result.get("minio_path"),
                    "chunk_text": result.get("chunk_text", ""),
                    "chunk_type": result.get("chunk_type"),
                    "type": "image",
                    "spatial_link": True
                })
            
            return images
            
        except Exception as e:
            logger.warning(f"⚠️ Failed to fetch spatially-linked images: {e}")
            return []

