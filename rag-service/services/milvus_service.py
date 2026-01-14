from pymilvus import Collection, connections, utility
from typing import List, Dict, Optional
import logging
from config import settings
import re


logger = logging.getLogger(__name__)


class MilvusService:
    COLLECTION_NAME = "rag_vectors"  # Legacy collection name (for backward compatibility)
    
    def __init__(self):
        connections.connect("default", host="localhost", port="19530")
        # Don't load default collection - use per-course collections instead
        self._default_collection = None
        logger.info(f"✅ Connected to Milvus")
    
    def get_collection_name(self, course_id: int) -> str:
        """Get collection name for a course (matches rag-ingest format)"""
        return f"course_{course_id}_chunks"
    
    def init_collection(self, course_id: int) -> Collection:
        """Initialize or load collection for a course"""
        collection_name = self.get_collection_name(course_id)
        
        if utility.has_collection(collection_name):
            collection = Collection(collection_name)
            collection.load()
            logger.debug(f"✅ Loaded collection: {collection_name}")
            return collection
        else:
            # Collection doesn't exist - this is expected if no data ingested yet
            logger.warning(f"⚠️ Collection {collection_name} does not exist yet")
            raise ValueError(f"Collection {collection_name} does not exist. Please ingest data first.")
    
    def _get_collection(self, course_id: str) -> Collection:
        """Get collection for a course (with fallback to legacy collection)"""
        try:
            course_id_int = int(course_id)
            return self.init_collection(course_id_int)
        except (ValueError, Exception) as e:
            # Fallback to legacy collection if course_id is invalid or collection doesn't exist
            logger.warning(f"⚠️ Using legacy collection (course_id={course_id}): {e}")
            if self._default_collection is None:
                if utility.has_collection(self.COLLECTION_NAME):
                    self._default_collection = Collection(self.COLLECTION_NAME)
                    self._default_collection.load()
                else:
                    raise ValueError(f"Neither course collection nor legacy collection exists")
            return self._default_collection
    
    def hybrid_search(
        self, 
        query_embedding: List[float], 
        query_text: str,
        course_id: str, 
        top_k: int = 20,
        file_id: Optional[str] = None,
        anatomical_filter: Optional[str] = None
    ) -> List[Dict]:
        """Hybrid search: Semantic (vector) + Keyword boost (optional) with anatomical filtering"""
        try:
            # Extract keywords from query
            keywords = self._extract_keywords(query_text)
            
            search_params = {
                "metric_type": "COSINE",
                "params": {"ef": 256}  # Higher ef for better recall (increased for medical terminology)
            }
            
            course_id_int = int(course_id)
            file_filter = f' && file_id == {int(file_id)}' if file_id else ''
            
            # ✅ Add anatomical filter if provided
            anatomical_filter_expr = ''
            if anatomical_filter:
                # Filter by anatomical location in chunk_text
                # Use LIKE for case-insensitive matching
                anatomical_filter_expr = f' && chunk_text like "%{anatomical_filter}%"'
                logger.info(f"   🦷 Applying anatomical filter: {anatomical_filter}")
            
            base_filter = f'course_id == {course_id_int}{file_filter}{anatomical_filter_expr}'
            collection = self._get_collection(course_id)
            contexts = []
            
            # Step 1: ALWAYS do semantic search first (primary method)
            # This is critical for medical terminology where English abbreviations may not match Arabic text
            logger.info(f"🔍 Semantic search (primary): top_k={top_k * 2} for better recall")
            semantic_results = collection.search(
                data=[query_embedding],
                anns_field="text_embedding",
                param=search_params,
                limit=top_k * 2,  # Get more results for better recall
                expr=base_filter,
                output_fields=["course_id", "chunk_text", "file_id", "chunk_type", "chunk_id", "page_number", "minio_path"]
            )
            
            for hits in semantic_results:
                for hit in hits:
                    contexts.append({
                        "chunk_text": hit.entity.get("chunk_text"),
                        "score": round(hit.score, 4),
                        "file_id": hit.entity.get("file_id"),
                        "chunk_type": hit.entity.get("chunk_type"),
                        "chunk_id": hit.entity.get("chunk_id"),
                        "page_number": hit.entity.get("page_number"),
                        "minio_path": hit.entity.get("minio_path"),
                        "type": "text",
                        "search_method": "semantic"
                    })
            
            logger.info(f"✅ Semantic search: {len(contexts)} chunks found")
            
            # Step 2: Optionally boost with keyword search (if keywords are found and semantic results are low)
            if keywords and len(keywords) >= 1 and len(contexts) < top_k:
                logger.info(f"🔍 Keyword boost: searching with keywords: {keywords[:3]}")
                # Build filter with OR for keywords (more lenient)
                keyword_conditions = " || ".join([
                    f'chunk_text like "%{kw}%"' for kw in keywords[:3]
                ])
                keyword_filter = f'{base_filter} && ({keyword_conditions})'
                
                keyword_results = collection.search(
                    data=[query_embedding],
                    anns_field="text_embedding",
                    param=search_params,
                    limit=top_k,
                    expr=keyword_filter,
                    output_fields=["course_id", "chunk_text", "file_id", "chunk_type", "chunk_id", "page_number", "minio_path"]
                )
                
                # Merge keyword results (avoid duplicates, boost scores for keyword matches)
                existing_ids = {ctx.get("chunk_id") for ctx in contexts}
                keyword_count = 0
                for hits in keyword_results:
                    for hit in hits:
                        chunk_id = hit.entity.get("chunk_id")
                        if chunk_id not in existing_ids:
                            # New result from keyword search
                            contexts.append({
                                "chunk_text": hit.entity.get("chunk_text"),
                                "score": round(hit.score * 1.1, 4),  # Slight boost for keyword match
                                "file_id": hit.entity.get("file_id"),
                                "chunk_id": chunk_id,
                                "chunk_type": hit.entity.get("chunk_type"),
                                "page_number": hit.entity.get("page_number"),
                                "minio_path": hit.entity.get("minio_path"),
                                "type": "text",
                                "search_method": "keyword"
                            })
                            keyword_count += 1
                        else:
                            # Boost existing result if it matches keywords
                            for ctx in contexts:
                                if ctx.get("chunk_id") == chunk_id:
                                    ctx["score"] = round(max(ctx.get("score", 0), hit.score * 1.1), 4)
                                    ctx["search_method"] = "semantic+keyword"
                                    break
                
                logger.info(f"✅ Keyword boost: added {keyword_count} new chunks, boosted existing matches")
            
            # Sort by score and return top_k
            contexts.sort(key=lambda x: x.get("score", 0), reverse=True)
            return contexts[:top_k]
        
        except Exception as e:
            logger.error(f"❌ Hybrid search failed: {e}")
            # Fallback to pure semantic search
            return self.search(query_embedding, course_id, top_k)
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Enhanced Arabic/English keyword extraction with normalization"""
        from collections import Counter
        
        # Extended Arabic stop words
        arabic_stop_words = {
            "ما", "هي", "هو", "في", "من", "إلى", "على", "عن", "هذا", "هذه",
            "التي", "الذي", "أن", "أو", "و", "ثم", "لكن", "بل", "إذا", "كان",
            "كانت", "يكون", "تكون", "هل", "هناك", "كيف", "لماذا", "أين", "متى",
            "ماذا", "كم", "أي", "كل", "بين", "حول", "عند", "منذ", "خلال",
            "بعد", "قبل", "حتى", "مع", "دون", "ذلك", "تلك", "هؤلاء", "أولئك",
            "يمكن", "يجب", "لا", "نعم", "شرح", "أكثر", "المزيد", "تقديم", "يتم",
            "معنى", "تعريف", "ما هو", "ما هي", "ما معنى", "ما المقصود", "ما",
            "هذا", "تلك", "هذه", "هؤلاء", "أولئك", "نحو", "أنت", "أنتم", "هم", "هن"
        }
        
        english_stop_words = {
            "the", "is", "what", "how", "a", "an", "and", "or", "but", "in", "on",
            "at", "to", "for", "of", "with", "by", "from", "as", "this", "that",
            "these", "those", "can", "could", "would", "should", "will", "be",
            "been", "being", "have", "has"
        }
        
        stop_words = arabic_stop_words | english_stop_words
        
        # Normalize Arabic (remove diacritics, normalize Alef)
        def normalize_arabic(text: str) -> str:
            text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
            text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
            return text.lower()
        
        normalized = normalize_arabic(text)
        
        # Extract words (Arabic + English)
        words = re.findall(r'[\w\u0600-\u06FF]+', normalized)
        
        # Filter stop words and short words
        keywords = [
            w for w in words 
            if w not in stop_words and len(w) > 2
        ]
        
        # Count frequency and return top keywords
        word_freq = Counter(keywords)
        top_keywords = [word for word, _ in word_freq.most_common(5)]
        
        return top_keywords
    
    def search(self, query_embedding: List[float], course_id: str, top_k: int = 5, file_id: Optional[str] = None) -> List[Dict]:
        """Standard semantic search (fallback)"""
        try:
            search_params = {
                "metric_type": "COSINE",
                "params": {"ef": 64}
            }
            
            # Build filter expression with optional file_id (file_id is INT64 in Milvus, so no quotes)
            # Convert string to int for comparison
            file_filter = f' && file_id == {int(file_id)}' if file_id else ''
            # course_id is INT64, so no quotes
            course_id_int = int(course_id)
            filter_expr = f'course_id == {course_id_int}{file_filter}'
            
            collection = self._get_collection(course_id)
            results = collection.search(
                data=[query_embedding],
                anns_field="text_embedding",  # Use text_embedding field (matches rag-ingest schema)
                param=search_params,
                limit=top_k,
                expr=filter_expr,
                output_fields=["course_id", "chunk_text", "file_id", "chunk_type", "chunk_id", "page_number", "minio_path"]
            )
            
            contexts = []
            for hits in results:
                for hit in hits:
                    contexts.append({
                        "chunk_text": hit.entity.get("chunk_text"),
                        "score": round(hit.score, 4),
                        "file_id": hit.entity.get("file_id"),
                        "chunk_type": hit.entity.get("chunk_type"),
                        "chunk_id": hit.entity.get("chunk_id"),
                        "distance": round(hit.distance, 4)
                    })
            
            logger.info(f"✅ Found {len(contexts)} similar chunks")
            return contexts
        
        except Exception as e:
            logger.error(f"❌ Milvus search failed: {e}")
            raise
    
    def get_course_files(self, course_id: str) -> List[Dict]:
        """Get unique files/lectures for a course"""
        try:
            # Query to get distinct file_id and chunk_type for the course
            from pymilvus import Collection
            import json
            
            # Use query to get distinct files
            # course_id is INT64, so no quotes
            course_id_int = int(course_id)
            expr = f'course_id == {course_id_int}'
            
            collection = self._get_collection(course_id)
            # Get a sample to extract file information
            results = collection.query(
                expr=expr,
                output_fields=["file_id", "chunk_type"],
                limit=10000  # Get enough to find all unique files
            )
            
            # Extract unique file combinations
            files_map = {}
            for result in results:
                file_id = result.get("file_id")
                chunk_type = result.get("chunk_type", "unknown")
                
                if file_id and file_id not in files_map:
                    files_map[file_id] = {
                        "file_id": file_id,
                        "chunk_type": chunk_type,
                        "name": f"Lecture/File {file_id}" if chunk_type == "pdf" else f"Audio {file_id}"
                    }
            
            files_list = list(files_map.values())
            logger.info(f"✅ Found {len(files_list)} unique files for course {course_id}")
            
            return files_list
        
        except Exception as e:
            logger.error(f"❌ Failed to get course files: {e}")
            return []
