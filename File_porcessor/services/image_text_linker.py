"""
Spatial Image-Text Linker Service
Links images to text chunks using spatial distance calculations and semantic matching

Features:
- Bounding box-based spatial proximity
- Caption and figure label matching
- Cross-page reference detection
- Confidence scoring
"""
import logging
import re
from typing import List, Dict, Tuple, Optional
from models.pdf import PDFChunk, PDFImage


logger = logging.getLogger(__name__)


class ImageTextLinker:
    """
    Advanced spatial linking between images and text chunks
    
    Uses multiple strategies:
    1. Spatial proximity (bounding box distance)
    2. Caption matching (figure labels, keywords)
    3. Semantic matching (surrounding text)
    """
    
    def __init__(self):
        self.max_spatial_distance = 200.0  # pixels
        self.same_page_boost = 0.3
        self.caption_match_boost = 0.4
        self.reference_match_boost = 0.5
        
        logger.info("✅ ImageTextLinker initialized with spatial analysis")
    
    def link_images_to_chunks(
        self,
        chunk_records: List[PDFChunk],
        image_records: List[PDFImage],
        pages_data: List[Dict]
    ) -> Tuple[List[PDFChunk], List[PDFImage]]:
        """
        Main entry point: Link images to chunks using spatial + semantic analysis
        
        Args:
            chunk_records: List of PDFChunk ORM objects
            image_records: List of PDFImage ORM objects
            pages_data: List of page dicts with text_blocks from extraction
        
        Returns:
            (updated_chunks, updated_images) with bidirectional associations
        """
        if not chunk_records or not image_records:
            logger.info("No chunks or images to link")
            return chunk_records, image_records
        
        logger.info(f"🔗 Linking {len(image_records)} images to {len(chunk_records)} chunks")
        
        # Build indexes for fast lookup
        chunks_by_page = self._index_chunks_by_page(chunk_records)
        pages_index = {p['page_num']: p for p in pages_data}
        
        linked_images = 0
        linked_chunks = set()
        
        # Process each image
        for image in image_records:
            associations = self._find_chunk_associations(
                image=image,
                chunks_by_page=chunks_by_page,
                pages_index=pages_index,
                all_chunks=chunk_records
            )
            
            if associations:
                # Update image with associations
                image.associated_chunk_ids = [a['chunk_id'] for a in associations[:5]]
                image.primary_chunk_id = associations[0]['chunk_id']
                image.association_confidence = associations[0]['confidence']
                
                # Update chunks with image associations
                for assoc in associations:
                    chunk = next((c for c in chunk_records if c.id == assoc['chunk_id']), None)
                    if chunk:
                        if chunk.associated_image_ids is None:
                            chunk.associated_image_ids = []
                        if image.id not in chunk.associated_image_ids:
                            chunk.associated_image_ids.append(image.id)
                        
                        chunk.has_nearby_images = True
                        
                        # Store association metadata
                        if chunk.image_association_metadata is None:
                            chunk.image_association_metadata = {}
                        chunk.image_association_metadata[str(image.id)] = {
                            'distance': assoc.get('distance'),
                            'confidence': assoc['confidence'],
                            'type': assoc['type']
                        }
                        
                        linked_chunks.add(chunk.id)
                
                linked_images += 1
        
        logger.info(f"✅ Linked {linked_images} images to {len(linked_chunks)} unique chunks")
        return chunk_records, image_records
    
    def _find_chunk_associations(
        self,
        image: PDFImage,
        chunks_by_page: Dict,
        pages_index: Dict,
        all_chunks: List[PDFChunk]
    ) -> List[Dict]:
        """
        Find all relevant chunks for an image with confidence scores
        
        Returns:
            [
                {
                    'chunk_id': int,
                    'confidence': float (0.0-1.0),
                    'distance': float,
                    'type': str
                }
            ]
        Sorted by confidence (highest first)
        """
        associations = []
        img_page = image.page_number
        img_bbox = image.bbox
        
        # Strategy 1: Spatial proximity (same page)
        page_chunks = chunks_by_page.get(img_page, [])
        if img_bbox and isinstance(img_bbox, dict):
            page_data = pages_index.get(img_page, {})
            text_blocks = page_data.get('text_blocks', [])
            
            spatial_associations = self._find_spatial_associations(
                img_bbox=img_bbox,
                chunks=page_chunks,
                text_blocks=text_blocks
            )
            associations.extend(spatial_associations)
        else:
            # Fallback: all chunks on same page (lower confidence)
            for chunk in page_chunks[:3]:
                associations.append({
                    'chunk_id': chunk.id,
                    'confidence': 0.4,
                    'distance': None,
                    'type': 'same_page_no_bbox'
                })
        
        # Strategy 2: Caption/Figure label matching (all pages)
        if image.figure_label or image.caption:
            caption_associations = self._find_caption_associations(
                image=image,
                all_chunks=all_chunks
            )
            associations.extend(caption_associations)
        
        # Strategy 3: Full-page screenshots link to all page chunks
        if image.image_type == 'full_page':
            for chunk in page_chunks:
                if not any(a['chunk_id'] == chunk.id for a in associations):
                    associations.append({
                        'chunk_id': chunk.id,
                        'confidence': 0.6,
                        'distance': None,
                        'type': 'full_page_screenshot'
                    })
        
        # Merge duplicate chunk_ids (keep highest confidence)
        merged = {}
        for assoc in associations:
            chunk_id = assoc['chunk_id']
            if chunk_id not in merged or assoc['confidence'] > merged[chunk_id]['confidence']:
                merged[chunk_id] = assoc
        
        # Sort by confidence
        final_associations = sorted(merged.values(), key=lambda x: x['confidence'], reverse=True)
        
        return final_associations
    
    def _find_spatial_associations(
        self,
        img_bbox: Dict,
        chunks: List[PDFChunk],
        text_blocks: List[Dict]
    ) -> List[Dict]:
        """
        Find chunks near an image using bounding box distance calculation
        
        Returns associations with distance-based confidence
        """
        associations = []
        
        for chunk in chunks:
            # Calculate distance to chunk
            if chunk.bbox and isinstance(chunk.bbox, dict):
                # Chunk has bbox - direct calculation
                distance = self._calculate_bbox_distance(img_bbox, chunk.bbox)
            else:
                # Chunk has no bbox - estimate from text blocks
                distance = self._estimate_chunk_distance(
                    img_bbox=img_bbox,
                    chunk=chunk,
                    text_blocks=text_blocks
                )
            
            if distance is not None and distance < self.max_spatial_distance * 2:
                # Calculate confidence based on distance
                # Closer = higher confidence
                if distance == 0:
                    confidence = 1.0
                elif distance < self.max_spatial_distance:
                    confidence = 0.9 - (distance / self.max_spatial_distance) * 0.4
                else:
                    confidence = 0.5 - ((distance - self.max_spatial_distance) / self.max_spatial_distance) * 0.3
                
                confidence = max(0.1, min(1.0, confidence))
                
                associations.append({
                    'chunk_id': chunk.id,
                    'confidence': round(confidence, 3),
                    'distance': round(distance, 2),
                    'type': 'spatial_proximity'
                })
        
        return associations
    
    def _find_caption_associations(
        self,
        image: PDFImage,
        all_chunks: List[PDFChunk]
    ) -> List[Dict]:
        """
        Find chunks that reference this image via caption/figure label
        
        Detects patterns like:
        - "شكل 3"
        - "Figure 2"
        - "كما في الشكل"
        - Caption text matches
        """
        associations = []
        
        # Build search patterns
        search_terms = []
        
        if image.figure_label:
            # Exact label match
            search_terms.append(image.figure_label)
            
            # Extract number from label
            number_match = re.search(r'\d+', image.figure_label)
            if number_match:
                number = number_match.group()
                # Arabic patterns
                search_terms.extend([
                    f"شكل {number}",
                    f"الشكل {number}",
                    f"صورة {number}",
                    f"رسم {number}",
                    f"جدول {number}",
                    f"معادلة {number}"
                ])
                # English patterns
                search_terms.extend([
                    f"Figure {number}",
                    f"Fig. {number}",
                    f"Fig {number}",
                    f"Table {number}",
                    f"Equation {number}"
                ])
        
        if image.caption:
            # Extract key phrases from caption (first 50 chars)
            caption_snippet = image.caption[:50].strip()
            if len(caption_snippet) > 10:
                search_terms.append(caption_snippet)
        
        # Search for terms in chunks
        for chunk in all_chunks:
            chunk_text_lower = chunk.chunk_text.lower()
            
            for term in search_terms:
                if term.lower() in chunk_text_lower:
                    # Calculate match quality
                    if image.figure_label and term == image.figure_label:
                        confidence = 0.95  # Exact figure label match
                    elif term.startswith(('شكل', 'Figure', 'Fig')):
                        confidence = 0.85  # Figure reference
                    else:
                        confidence = 0.70  # Caption content match
                    
                    associations.append({
                        'chunk_id': chunk.id,
                        'confidence': confidence,
                        'distance': None,
                        'type': 'caption_match'
                    })
                    break  # Only count once per chunk
        
        return associations
    
    def _calculate_bbox_distance(self, bbox1: Dict, bbox2: Dict) -> float:
        """
        Calculate minimum Euclidean distance between two bounding boxes
        
        Returns:
            - 0.0 if boxes overlap
            - Distance in pixels if boxes are separate
        """
        try:
            x1_min, y1_min = bbox1.get('x0', 0), bbox1.get('y0', 0)
            x1_max, y1_max = bbox1.get('x1', 0), bbox1.get('y1', 0)
            
            x2_min, y2_min = bbox2.get('x0', 0), bbox2.get('y0', 0)
            x2_max, y2_max = bbox2.get('x1', 0), bbox2.get('y1', 0)
            
            # Check for overlap
            if not (x1_max < x2_min or x2_max < x1_min or 
                    y1_max < y2_min or y2_max < y1_min):
                return 0.0  # Boxes overlap
            
            # Calculate minimum distance
            dx = max(0, x2_min - x1_max, x1_min - x2_max)
            dy = max(0, y2_min - y1_max, y1_min - y2_max)
            
            return (dx**2 + dy**2)**0.5
        
        except Exception as e:
            logger.warning(f"⚠️ Bbox distance calculation failed: {e}")
            return float('inf')
    
    def _estimate_chunk_distance(
        self,
        img_bbox: Dict,
        chunk: PDFChunk,
        text_blocks: List[Dict]
    ) -> Optional[float]:
        """
        Estimate distance when chunk doesn't have bbox
        
        Strategy: Find text blocks that contain chunk text, use their bboxes
        """
        if not text_blocks or not chunk.chunk_text:
            return None
        
        # Get first few words of chunk as fingerprint
        chunk_words = chunk.chunk_text.split()[:10]
        
        min_distance = float('inf')
        
        # Find text blocks that overlap with chunk
        for block in text_blocks:
            block_text = block.get('text', '')
            
            # Check if this block might be part of the chunk
            if any(word in block_text for word in chunk_words[:3]):
                block_bbox = block.get('bbox')
                if block_bbox:
                    distance = self._calculate_bbox_distance(img_bbox, block_bbox)
                    min_distance = min(min_distance, distance)
        
        return min_distance if min_distance < float('inf') else None
    
    def _index_chunks_by_page(self, chunks: List[PDFChunk]) -> Dict[int, List[PDFChunk]]:
        """Build page index for fast lookup"""
        index = {}
        for chunk in chunks:
            page = chunk.page_number
            if page not in index:
                index[page] = []
            index[page].append(chunk)
        return index


# Global instance
_image_text_linker: Optional[ImageTextLinker] = None


def get_image_text_linker() -> ImageTextLinker:
    """Get or create global image-text linker instance"""
    global _image_text_linker
    
    if _image_text_linker is None:
        _image_text_linker = ImageTextLinker()
    
    return _image_text_linker
