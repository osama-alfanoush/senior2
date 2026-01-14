from sqlalchemy.orm import Session
from sqlalchemy import text
from typing import Dict, List, Optional
import logging
import numpy as np
from services.embedding_service import EmbeddingService
from services.milvus_service import MilvusService
from config import settings
import time
import io

# Semantic chunking (optional)
try:
    from services.semantic_chunking_service import get_semantic_chunking_service
    SEMANTIC_CHUNKING_AVAILABLE = True
except ImportError:
    SEMANTIC_CHUNKING_AVAILABLE = False

# Image embedding services
try:
    from services.colpali_embedding_service import ColPaliEmbeddingService
    COLPALI_AVAILABLE = True
except ImportError:
    COLPALI_AVAILABLE = False

try:
    from services.siglip_embedding_service import SigLIPEmbeddingService
    SIGLIP_AVAILABLE = True
except ImportError:
    SIGLIP_AVAILABLE = False

from PIL import Image

logger = logging.getLogger(__name__)


class AdaptiveBatchProcessor:
    """Adaptive batch size processor that adjusts based on performance"""
    
    def __init__(self, initial_batch_size: int = 100, target_duration: float = 5.0):
        self.batch_size = initial_batch_size
        self.target_duration = target_duration
        self.performance_history = []
        self.max_history = 10
        self.min_batch_size = 50
        self.max_batch_size = 200
    
    def adjust_batch_size(self, duration: float) -> int:
        """Adjust batch size based on performance"""
        self.performance_history.append(duration)
        if len(self.performance_history) > self.max_history:
            self.performance_history.pop(0)
        
        avg_duration = sum(self.performance_history) / len(self.performance_history)
        
        if avg_duration < self.target_duration * 0.7:
            new_size = min(self.max_batch_size, int(self.batch_size * 1.2))
            if new_size != self.batch_size:
                logger.info(f"⚡ Increasing batch size: {self.batch_size} → {new_size}")
                self.batch_size = new_size
        elif avg_duration > self.target_duration * 1.5:
            new_size = max(self.min_batch_size, int(self.batch_size * 0.8))
            if new_size != self.batch_size:
                logger.info(f"⚠️ Decreasing batch size: {self.batch_size} → {new_size}")
                self.batch_size = new_size
        
        return self.batch_size


class IngestService:
    def __init__(self):
        self.embedding_service = EmbeddingService(settings.ollama_url, settings.embedding_model)
        self.milvus_service = MilvusService()
        initial_batch_size = settings.batch_size if hasattr(settings, 'batch_size') else 100
        target_duration = settings.target_batch_duration if hasattr(settings, 'target_batch_duration') else 5.0
        self.batch_processor = AdaptiveBatchProcessor(
            initial_batch_size=initial_batch_size,
            target_duration=target_duration
        )
        self.batch_size = initial_batch_size
        
        # Image embedding services (lazy loading)
        self.colpali_service = None
        self.siglip_service = None
        
        if COLPALI_AVAILABLE:
            try:
                self.colpali_service = ColPaliEmbeddingService()
                logger.info("✅ ColPali service available")
            except Exception as e:
                logger.warning(f"⚠️ ColPali initialization failed: {e}")
        
        if SIGLIP_AVAILABLE:
            try:
                self.siglip_service = SigLIPEmbeddingService()
                logger.info("✅ SigLIP service available")
            except Exception as e:
                logger.warning(f"⚠️ SigLIP initialization failed: {e}")
        
        # Semantic chunking service (lazy loading)
        self.semantic_chunker = None
        self.use_semantic_chunking = getattr(settings, 'use_semantic_chunking', False)
        
        if self.use_semantic_chunking and SEMANTIC_CHUNKING_AVAILABLE:
            logger.info("✅ Semantic chunking enabled (will be loaded on first use)")
        elif self.use_semantic_chunking and not SEMANTIC_CHUNKING_AVAILABLE:
            logger.warning("⚠️ Semantic chunking requested but service not available")
            self.use_semantic_chunking = False
        
        logger.info(f"✅ IngestService initialized with adaptive batch processing (initial size: {self.batch_size})")
        logger.info(f"   Semantic Chunking: {'ENABLED' if self.use_semantic_chunking else 'DISABLED'}")
    
    def process_pending_chunks(self, db: Session, chunk_type: str = "all", course_id: int = None) -> Dict:
        """Process text chunks (PDF + Transcription) with spatial linking metadata"""
        logger.info("=" * 80)
        logger.info(f"🚀 STARTING TEXT CHUNK PROCESSING")
        logger.info(f"   Chunk Type: {chunk_type}")
        logger.info(f"   Course ID: {course_id if course_id else 'ALL COURSES'}")
        logger.info("=" * 80)
        
        results = {"pdf": 0, "transcription": 0, "total": 0, "batches": 0, "duration_seconds": 0}
        start_time = time.time()
        
        # Process PDF chunks
        if chunk_type in ["all", "pdf"]:
            logger.info("📄 Processing PDF chunks...")
            pdf_count, pdf_batches = self._process_pdf_chunks(db, course_id)
            results["pdf"] = pdf_count
            results["total"] += pdf_count
            results["batches"] += pdf_batches
            logger.info(f"✅ PDF chunks completed: {pdf_count} chunks in {pdf_batches} batches")
        
        # Process Transcription chunks
        if chunk_type in ["all", "transcription"]:
            logger.info("🎤 Processing Transcription chunks...")
            trans_count, trans_batches = self._process_transcription_chunks(db, course_id)
            results["transcription"] = trans_count
            results["total"] += trans_count
            results["batches"] += trans_batches
            logger.info(f"✅ Transcription chunks completed: {trans_count} chunks in {trans_batches} batches")
        
        results["duration_seconds"] = round(time.time() - start_time, 2)
        logger.info("=" * 80)
        logger.info(f"🎉 TEXT PROCESSING COMPLETE")
        logger.info(f"   Total Processed: {results['total']} chunks")
        logger.info(f"   Total Batches: {results['batches']}")
        logger.info(f"   Duration: {results['duration_seconds']}s")
        logger.info("=" * 80)
        return results
    
    def _process_pdf_chunks(self, db: Session, course_id: int = None) -> tuple:
        """Process PDF chunks with spatial linking metadata and optional semantic re-chunking"""
        logger.info(f"📄 Starting PDF chunk processing (course_id={course_id})")
        logger.info(f"   Semantic Chunking: {'ENABLED' if self.use_semantic_chunking else 'DISABLED'}")
        total_processed = 0
        batch_count = 0
        
        # Initialize semantic chunker if enabled (lazy load)
        if self.use_semantic_chunking and self.semantic_chunker is None:
            try:
                self.semantic_chunker = get_semantic_chunking_service()
                logger.info("✅ Semantic chunking service loaded")
            except Exception as e:
                logger.error(f"❌ Failed to load semantic chunking service: {e}")
                logger.warning("⚠️ Falling back to standard chunking")
                self.use_semantic_chunking = False
        
        # Query strategy: group by file_id for semantic chunking, or batch by id for standard
        if self.use_semantic_chunking:
            # Fetch ALL pending chunks grouped by file_id for semantic re-chunking
            query = """
                SELECT 
                    pc.id, 
                    pc.course_id, 
                    pc.file_id, 
                    pc.chunk_text, 
                    pc.chunk_index, 
                    pc.page_number,
                    pc.has_nearby_images,
                    pc.associated_image_ids
                FROM pdf_chunks pc
                WHERE pc.embedding_generated = false
                  AND (:course_id IS NULL OR pc.course_id = :course_id)
                ORDER BY pc.file_id, pc.chunk_index
            """
        else:
            # Standard batch processing
            query = """
            SELECT 
                pc.id, 
                pc.course_id, 
                pc.file_id, 
                pc.chunk_text, 
                pc.chunk_index, 
                pc.page_number,
                pc.has_nearby_images,
                pc.associated_image_ids
            FROM pdf_chunks pc
            WHERE pc.embedding_generated = false
              AND (:course_id IS NULL OR pc.course_id = :course_id)
            ORDER BY pc.id 
            LIMIT :batch_size
        """
        
        # Process with semantic chunking
        if self.use_semantic_chunking:
            # ✅ MEMORY OPTIMIZATION: Process files in batches to avoid memory issues
            MAX_FILES_PER_BATCH = 10  # Process 10 files at a time
            
            all_semantic_chunks = []
            total_original_chunks = 0
            
            while True:
                # Fetch distinct file_ids with pending chunks
                file_query = text("""
                    SELECT DISTINCT file_id 
                    FROM pdf_chunks 
                    WHERE embedding_generated = false
                    AND (:course_id IS NULL OR course_id = :course_id)
                    ORDER BY file_id
                    LIMIT :limit
                """)
                
                file_ids_result = db.execute(file_query, {
                    "course_id": course_id, 
                    "limit": MAX_FILES_PER_BATCH
                }).fetchall()
                
                if not file_ids_result:
                    break
                
                file_ids = [f[0] for f in file_ids_result]
                logger.info(f"📦 Processing {len(file_ids)} files for semantic chunking...")
                
                # Fetch chunks for these files
                file_query = text("""
                    SELECT id, course_id, file_id, chunk_text, chunk_index, 
                           page_number, has_nearby_images, associated_image_ids
                    FROM pdf_chunks
                    WHERE embedding_generated = false
                    AND file_id = ANY(:file_ids)
                    ORDER BY file_id, chunk_index
                """)
                
                result = db.execute(file_query, {"file_ids": file_ids}).fetchall()
                
                if not result:
                    break
                
                logger.info(f"📥 Fetched {len(result)} PDF chunks for {len(file_ids)} files")
                
                # Group by file_id
                chunks_by_file = {}
                batch_original_chunk_ids = []  # Track original IDs for this batch
                
                for r in result:
                    file_id = r[2]
                    if file_id not in chunks_by_file:
                        chunks_by_file[file_id] = []
                    
                    chunk_text = r[3] or ""
                    if not chunk_text or len(chunk_text.strip()) < 10:
                        continue
                    
                    # Truncate if too large
                    if len(chunk_text) > 30000:
                        chunk_text = chunk_text[:30000]
                    
                    image_ids_array = r[7] if r[7] else []
                    image_ids_str = ','.join(str(img_id) for img_id in image_ids_array) if image_ids_array else ''
                    
                    chunk_data = {
                        "chunk_id": r[0],
                        "course_id": r[1],
                        "file_id": r[2],
                        "chunk_text": chunk_text,
                        "chunk_type": "pdf_text",
                        "chunk_index": r[4] if r[4] else 0,
                        "page_number": r[5] if r[5] else 0,
                        "has_images": r[6] if r[6] else False,
                        "image_ids": image_ids_str
                    }
                    
                    chunks_by_file[file_id].append(chunk_data)
                    batch_original_chunk_ids.append(r[0])  # Track for cleanup
                
                # Process each file with semantic re-chunking
                batch_semantic_chunks = []
                
                for file_id, file_chunks in chunks_by_file.items():
                    logger.info(f"🔄 Semantic re-chunking file {file_id} ({len(file_chunks)} chunks)...")
                    
                    try:
                        # Apply semantic re-chunking
                        semantic_chunks = self.semantic_chunker.rechunk_by_file(
                            file_chunks,
                            min_tokens=100,
                            max_tokens=400,
                            similarity_threshold=0.75
                        )
                        
                        batch_semantic_chunks.extend(semantic_chunks)
                        total_original_chunks += len(file_chunks)
                        
                        logger.info(f"✅ File {file_id}: {len(file_chunks)} → {len(semantic_chunks)} semantic chunks")
                        
                    except Exception as e:
                        logger.error(f"❌ Semantic re-chunking failed for file {file_id}: {e}")
                        logger.warning(f"⚠️ Falling back to original chunks for file {file_id}")
                        batch_semantic_chunks.extend(file_chunks)
                        total_original_chunks += len(file_chunks)
                
                # Add to total
                all_semantic_chunks.extend(batch_semantic_chunks)
                
                # Mark original chunks as processed (since we're replacing them with semantic chunks)
                if batch_original_chunk_ids:
                    logger.debug(f"📝 Marking {len(batch_original_chunk_ids)} original chunks as processed...")
                    update_query = text("""
                        UPDATE pdf_chunks 
                        SET embedding_generated = true, 
                            milvus_vector_id = 'semantic_rechunked'
                        WHERE id = ANY(:chunk_ids)
                    """)
                    db.execute(update_query, {"chunk_ids": batch_original_chunk_ids})
                    db.commit()
            
            # ✅ SEMANTIC CHUNKING METRICS
            if all_semantic_chunks and total_original_chunks > 0:
                compression_ratio = total_original_chunks / len(all_semantic_chunks) if len(all_semantic_chunks) > 0 else 0
                avg_chunk_size = sum(len(c['chunk_text'].split()) for c in all_semantic_chunks) / len(all_semantic_chunks) if all_semantic_chunks else 0
                
                logger.info("=" * 80)
                logger.info("📊 SEMANTIC CHUNKING METRICS")
                logger.info(f"  Original Chunks: {total_original_chunks}")
                logger.info(f"  Semantic Chunks: {len(all_semantic_chunks)}")
                logger.info(f"  Compression Ratio: {compression_ratio:.2f}x")
                logger.info(f"  Avg Chunk Size: {avg_chunk_size:.0f} words")
                logger.info("=" * 80)
            
            # Use semantic chunks for embedding
            chunks = all_semantic_chunks
            
            if not chunks:
                logger.info(f"✅ No semantic chunks to process")
                return 0, 0
            
            # Process semantic chunks in batches
            batch_size = self.batch_processor.batch_size
            for batch_start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[batch_start:batch_start + batch_size]
                batch_count += 1
                
                logger.info(f"🔤 Generating embeddings for batch {batch_count} ({len(batch_chunks)} semantic chunks)...")
                embed_start = time.time()
                
                # Generate embeddings
                texts = [c["chunk_text"] for c in batch_chunks]
                embeddings = self.embedding_service.embed_texts(texts)
                
                embed_duration = round(time.time() - embed_start, 2)
                logger.info(f"✅ Generated {len(embeddings)} embeddings in {embed_duration}s")
                
                # Add embeddings
                for i, chunk in enumerate(batch_chunks):
                    if i < len(embeddings):
                        chunk["text_embedding"] = embeddings[i]
                
                # Group by course and insert to Milvus
                chunks_by_course = {}
                for chunk in batch_chunks:
                    cid = chunk["course_id"]
                    if cid not in chunks_by_course:
                        chunks_by_course[cid] = []
                    chunks_by_course[cid].append(chunk)
                
                logger.info(f"💾 Inserting to Milvus ({len(chunks_by_course)} courses)...")
                milvus_start = time.time()
                
                # Insert per-course (note: these are new semantic chunks, no chunk_id to track)
                for cid, course_chunks in chunks_by_course.items():
                    logger.debug(f"   Inserting {len(course_chunks)} semantic chunks to course_{cid}_chunks")
                    count = self.milvus_service.insert_text_chunks(cid, course_chunks)
                    total_processed += count
                
                milvus_duration = round(time.time() - milvus_start, 2)
                logger.info(f"✅ Inserted to Milvus in {milvus_duration}s")
                
                batch_duration = round(time.time() - embed_start, 2)
                logger.info(
                    f"✅ Batch {batch_count}: {len(batch_chunks)} semantic chunks | "
                    f"Total: {total_processed} | Duration: {batch_duration}s"
                )
        
        else:
            # Standard batch processing (original logic)
            while True:
                batch_start = time.time()
                current_batch_size = self.batch_processor.batch_size
                self.batch_size = current_batch_size

                logger.debug(f"📦 Fetching batch {batch_count + 1} (size: {current_batch_size})...")

                # Fetch batch
                result = db.execute(
                    text(query),
                    {"course_id": course_id, "batch_size": current_batch_size}
                ).fetchall()

                if not result:
                    logger.info(f"✅ No more PDF chunks to process (total batches: {batch_count})")
                    break

                logger.info(f"📥 Fetched {len(result)} PDF chunks from database")
                
            # Prepare chunks with spatial metadata
            chunks = []
            for r in result:
                chunk_text = r[3] or ""
                if not chunk_text or len(chunk_text.strip()) < 10:
                    continue
                
                # Truncate if too large
                if len(chunk_text) > 30000:
                    chunk_text = chunk_text[:30000]
                
                # ✨ Parse associated_image_ids (PostgreSQL array to comma-separated string)
                image_ids_array = r[7] if r[7] else []
                image_ids_str = ','.join(str(img_id) for img_id in image_ids_array) if image_ids_array else ''
                
                chunks.append({
                    "chunk_id": r[0],
                    "course_id": r[1],
                    "file_id": r[2],
                    "chunk_text": chunk_text,
                    "chunk_type": "pdf_text",
                    "chunk_index": r[4] if r[4] else 0,
                    "page_number": r[5] if r[5] else 0,
                    "has_images": r[6] if r[6] else False,  # ✨ Spatial linking flag
                    "image_ids": image_ids_str  # ✨ Associated images
                })
            
                if not chunks:
                    logger.warning(f"⚠️ No valid chunks after filtering (skipped {len(result) - len(chunks)} empty chunks)")
                    break

                logger.info(f"🔤 Generating embeddings for {len(chunks)} chunks...")
                embed_start = time.time()

                # Generate embeddings
                texts = [c["chunk_text"] for c in chunks]
                embeddings = self.embedding_service.embed_texts(texts)

                embed_duration = round(time.time() - embed_start, 2)
                logger.info(f"✅ Generated {len(embeddings)} embeddings in {embed_duration}s")
            
            # Add embeddings
            for i, chunk in enumerate(chunks):
                if i < len(embeddings):
                    chunk["text_embedding"] = embeddings[i]
            
            # Group by course and insert to Milvus
            chunks_by_course = {}
            for chunk in chunks:
                cid = chunk["course_id"]
                if cid not in chunks_by_course:
                    chunks_by_course[cid] = []
                chunks_by_course[cid].append(chunk)
            
                logger.info(f"💾 Inserting to Milvus ({len(chunks_by_course)} courses)...")
                milvus_start = time.time()
                
            # Insert per-course
            chunk_ids = []
            for cid, course_chunks in chunks_by_course.items():
                logger.debug(f"   Inserting {len(course_chunks)} chunks to course_{cid}_chunks")
                count = self.milvus_service.insert_text_chunks(cid, course_chunks)
                total_processed += count
                chunk_ids.extend([c["chunk_id"] for c in course_chunks])

            milvus_duration = round(time.time() - milvus_start, 2)
            logger.info(f"✅ Inserted to Milvus in {milvus_duration}s")

            # Update PostgreSQL
            logger.debug(f"📝 Updating PostgreSQL flags for {len(chunk_ids)} chunks...")
            update_query = text("""
                UPDATE pdf_chunks 
                SET embedding_generated = true, 
                    milvus_vector_id = 'inserted'
                WHERE id = ANY(:chunk_ids)
            """)
            db.execute(update_query, {"chunk_ids": chunk_ids})
            db.commit()
            
            batch_count += 1
            batch_duration = round(time.time() - batch_start, 2)
            self.batch_processor.adjust_batch_size(batch_duration)
            
            logger.info(
                f"✅ Batch {batch_count}: {len(chunk_ids)} PDF chunks | "
                    f"Total: {total_processed} | Duration: {batch_duration}s | "
                    f"Batch size: {current_batch_size}"
            )
        
        if total_processed > 0:
            logger.info(f"🎉 PDF: {total_processed} chunks processed in {batch_count} batches")
        
        return total_processed, batch_count
    
    def _process_transcription_chunks(self, db: Session, course_id: int = None) -> tuple:
        """Process transcription chunks"""
        total_processed = 0
        batch_count = 0
        
        query = """
            SELECT 
                tc.id, 
                tc.course_id, 
                t.audio_file_id as file_id,
                tc.chunk_text, 
                tc.chunk_index, 
                tc.start_time, 
                tc.end_time
            FROM transcription_chunks tc
            JOIN transcriptions t ON tc.transcription_id = t.id
            WHERE tc.embedding_generated = false
              AND (:course_id IS NULL OR tc.course_id = :course_id)
            ORDER BY tc.id 
            LIMIT :batch_size
        """
        
        while True:
            batch_start = time.time()
            current_batch_size = self.batch_processor.batch_size
            
            result = db.execute(
                text(query),
                {"course_id": course_id, "batch_size": current_batch_size}
            ).fetchall()
            
            if not result:
                break
            
            chunks = []
            for r in result:
                chunk_text = r[3] or ""
                if not chunk_text or len(chunk_text.strip()) < 5:
                    continue
                
                if len(chunk_text) > 30000:
                    chunk_text = chunk_text[:30000]
                
                chunks.append({
                    "chunk_id": r[0],
                    "course_id": r[1],
                    "file_id": r[2] if r[2] else 0,
                    "chunk_text": chunk_text,
                    "chunk_type": "transcription",
                    "chunk_index": r[4] if r[4] else 0,
                    "page_number": 0,  # Transcriptions don't have pages
                    "has_images": False,
                    "image_ids": ''
                })
            
            if not chunks:
                break
            
            texts = [c["chunk_text"] for c in chunks]
            embeddings = self.embedding_service.embed_texts(texts)
            
            for i, chunk in enumerate(chunks):
                if i < len(embeddings):
                    chunk["text_embedding"] = embeddings[i]
            
            # Group by course and insert
            chunks_by_course = {}
            for chunk in chunks:
                cid = chunk["course_id"]
                if cid not in chunks_by_course:
                    chunks_by_course[cid] = []
                chunks_by_course[cid].append(chunk)
            
            chunk_ids = []
            for cid, course_chunks in chunks_by_course.items():
                count = self.milvus_service.insert_text_chunks(cid, course_chunks)
                total_processed += count
                chunk_ids.extend([c["chunk_id"] for c in course_chunks])
            
            update_query = text("""
                UPDATE transcription_chunks 
                SET embedding_generated = true, 
                    milvus_vector_id = 'inserted'
                WHERE id = ANY(:chunk_ids)
            """)
            db.execute(update_query, {"chunk_ids": chunk_ids})
            db.commit()
            
            batch_count += 1
            batch_duration = round(time.time() - batch_start, 2)
            self.batch_processor.adjust_batch_size(batch_duration)
            
            logger.info(
                f"✅ Batch {batch_count}: {len(chunk_ids)} transcription chunks | "
                f"Total: {total_processed} | Duration: {batch_duration}s"
            )
        
        if total_processed > 0:
            logger.info(f"🎉 TRANSCRIPTION: {total_processed} chunks processed in {batch_count} batches")
        
        return total_processed, batch_count
    
    def process_all_images(
        self, 
        db: Session, 
        course_id: int = None,
        image_type: str = "all"
    ) -> Dict:
        """Process all images (full pages + extracted figures)"""
        logger.info("=" * 80)
        logger.info(f"🖼️ STARTING IMAGE PROCESSING")
        logger.info(f"   Image Type: {image_type}")
        logger.info(f"   Course ID: {course_id if course_id else 'ALL COURSES'}")
        logger.info(f"   ColPali Available: {self.colpali_service is not None}")
        logger.info(f"   SigLIP Available: {self.siglip_service is not None}")
        logger.info("=" * 80)
        
        start_time = time.time()
        results = {
            'full_pages': {'processed': 0, 'batches': 0, 'duration': 0.0},
            'extracted_figures': {'processed': 0, 'batches': 0, 'duration': 0.0},
            'total': 0,
            'duration_seconds': 0.0
        }
        
        if image_type in ["all", "full_pages"]:
            logger.info("📄 Processing full page images (ColPali)...")
            full_page_results = self.process_full_page_images(db, course_id)
            results['full_pages'] = full_page_results
            logger.info(f"✅ Full page images: {full_page_results['processed']} processed")
        
        if image_type in ["all", "extracted_figures"]:
            logger.info("🖼️ Processing extracted figures (SigLIP)...")
            extracted_results = self.process_extracted_images(db, course_id)
            results['extracted_figures'] = extracted_results
            logger.info(f"✅ Extracted figures: {extracted_results['processed']} processed")
        
        results['total'] = results['full_pages']['processed'] + results['extracted_figures']['processed']
        results['duration_seconds'] = round(time.time() - start_time, 2)
        
        logger.info("=" * 80)
        logger.info(f"🎉 IMAGE PROCESSING COMPLETE")
        logger.info(f"   Full Pages: {results['full_pages']['processed']} images")
        logger.info(f"   Extracted Figures: {results['extracted_figures']['processed']} images")
        logger.info(f"   Total: {results['total']} images")
        logger.info(f"   Duration: {results['duration_seconds']}s")
        logger.info("=" * 80)
        
        return results
    
    def process_full_page_images(
        self, 
        db: Session, 
        course_id: int = None,
        batch_size: int = 8
    ) -> Dict:
        """Process full page images with ColPali embeddings"""
        if not self.colpali_service:
            logger.warning("⚠️ ColPali service not available")
            return {'processed': 0, 'batches': 0, 'duration': 0.0, 'success_rate': 0.0}
        
        # Check if model is loaded
        if not self.colpali_service.is_loaded:
            try:
                self.colpali_service.load_model()
            except Exception as e:
                logger.warning(f"⚠️ Failed to load ColPali model: {e}")
                return {'processed': 0, 'batches': 0, 'duration': 0.0, 'success_rate': 0.0}
        
        if not self.colpali_service.is_loaded:
            logger.warning("⚠️ ColPali model not loaded - skipping full page image processing")
            return {'processed': 0, 'batches': 0, 'duration': 0.0, 'success_rate': 0.0}
        
        start_time = time.time()
        total_processed = 0
        batch_count = 0
        total_items = 0
        
        try:
            query = """
                SELECT id, course_id, file_id, page_number, minio_path, image_width, image_height
                FROM pdf_images 
                WHERE image_type = 'full_page'
                  AND colpali_embedding_generated = false
                  AND (:course_id IS NULL OR course_id = :course_id)
                ORDER BY id 
                LIMIT :batch_size
            """
            
            while True:
                batch_start = time.time()
                result = db.execute(
                    text(query),
                    {"course_id": course_id, "batch_size": batch_size}
                ).fetchall()
                
                if not result:
                    break
                
                # Load images from MinIO
                images_data = []
                pil_images = []
                
                for row in result:
                    img_id, cid, file_id, page_num, minio_path, width, height = row
                    try:
                        image_bytes = self._download_image_from_minio(minio_path)
                        if image_bytes:
                            pil_image = Image.open(io.BytesIO(image_bytes))
                            pil_images.append(pil_image)
                            images_data.append({
                                'chunk_id': img_id,
                                'course_id': cid,
                                'file_id': file_id,
                                'page_number': page_num,
                                'minio_path': minio_path,
                                'image_type': 'full_page'
                            })
                    except Exception as e:
                        logger.warning(f"⚠️ Failed to load image {img_id}: {e}")
                        continue
                
                if not pil_images:
                    break
                
                # Generate embeddings
                logger.info(f"🔄 Generating ColPali embeddings for {len(pil_images)} images...")
                embed_start = time.time()
                
                try:
                    embeddings = self.colpali_service.batch_embed_pages(pil_images, batch_size=batch_size)
                    embed_duration = round(time.time() - embed_start, 2)
                    logger.info(f"✅ Generated {len(embeddings)} ColPali embeddings in {embed_duration}s")
                    
                    # Group by course
                    by_course = {}
                    for img_data, embedding in zip(images_data, embeddings):
                        cid = img_data['course_id']
                        if cid not in by_course:
                            by_course[cid] = []
                        
                        img_data['colpali_embedding'] = embedding.tolist()
                        img_data['chunk_text'] = ''  # Images don't have text
                        by_course[cid].append(img_data)
                    
                    # Insert per course
                    logger.info(f"💾 Inserting to Milvus ({len(by_course)} courses)...")
                    milvus_start = time.time()
                    img_ids = []
                    for cid, course_images in by_course.items():
                        logger.debug(f"   Inserting {len(course_images)} images to course_{cid}_chunks")
                        inserted_count = self.milvus_service.insert_image_vectors(
                            cid, course_images, embedding_type='colpali'
                        )
                        total_processed += inserted_count
                        img_ids.extend([img['chunk_id'] for img in course_images])
                    milvus_duration = round(time.time() - milvus_start, 2)
                    logger.info(f"✅ Inserted to Milvus in {milvus_duration}s")
                    
                    # Update PostgreSQL
                    logger.debug(f"📝 Updating PostgreSQL flags for {len(img_ids)} images...")
                    update_query = text("""
                        UPDATE pdf_images 
                        SET colpali_embedding_generated = true,
                            milvus_id_colpali = 'inserted'
                        WHERE id = ANY(:img_ids)
                    """)
                    db.execute(update_query, {"img_ids": img_ids})
                    db.commit()
                    
                    batch_count += 1
                    batch_duration = round(time.time() - batch_start, 2)
                    
                    logger.info(
                        f"✅ Batch {batch_count}: {len(img_ids)} full page images | "
                        f"Total: {total_processed} | Duration: {batch_duration}s"
                    )
                    
                    total_items += len(images_data)
                
                except Exception as e:
                    logger.error(f"❌ Failed to process batch: {e}")
                    break
            
            duration = round(time.time() - start_time, 2)
            success_rate = (total_processed / total_items * 100) if total_items > 0 else 0.0
            
            logger.info(f"🎉 Full page images: {total_processed} processed in {batch_count} batches")
            
            return {
                'processed': total_processed,
                'batches': batch_count,
                'duration': duration,
                'success_rate': success_rate
            }
        
        except Exception as e:
            logger.error(f"❌ Full page image processing failed: {e}")
            return {'processed': 0, 'batches': 0, 'duration': 0.0, 'success_rate': 0.0}
    
    def process_extracted_images(
        self,
        db: Session,
        course_id: int = None,
        batch_size: int = 16
    ) -> Dict:
        """Process extracted figures with SigLIP embeddings"""
        logger.info(f"🖼️ Starting extracted figure processing (course_id={course_id}, batch_size={batch_size})")
        
        if not self.siglip_service:
            logger.warning("⚠️ SigLIP service not available")
            return {'processed': 0, 'batches': 0, 'duration': 0.0, 'success_rate': 0.0}
        
        # Check if model is loaded
        if not self.siglip_service.is_loaded:
            logger.info("🔄 SigLIP model not loaded, attempting to load...")
            try:
                self.siglip_service.load_model()
                logger.info(f"✅ SigLIP model loaded on device: {self.siglip_service.device}")
            except Exception as e:
                logger.error(f"❌ Failed to load SigLIP model: {e}")
                return {'processed': 0, 'batches': 0, 'duration': 0.0, 'success_rate': 0.0}
        
        if not self.siglip_service.is_loaded:
            logger.warning("⚠️ SigLIP model not loaded - skipping extracted figure processing")
            return {'processed': 0, 'batches': 0, 'duration': 0.0, 'success_rate': 0.0}
        
        start_time = time.time()
        total_processed = 0
        batch_count = 0
        total_items = 0
        
        try:
            query = """
                SELECT id, course_id, file_id, page_number, image_index, minio_path, 
                       image_width, image_height, caption, figure_label
                FROM pdf_images 
                WHERE image_type = 'extracted_figure'
                  AND siglip_embedding_generated = false
                  AND (:course_id IS NULL OR course_id = :course_id)
                ORDER BY id 
                LIMIT :batch_size
            """
            
            while True:
                batch_start = time.time()
                logger.debug(f"📦 Fetching batch {batch_count + 1} (size: {batch_size})...")
                
                result = db.execute(
                    text(query),
                    {"course_id": course_id, "batch_size": batch_size}
                ).fetchall()
                
                if not result:
                    logger.info(f"✅ No more extracted figures to process (total batches: {batch_count})")
                    break
                
                logger.info(f"📥 Fetched {len(result)} extracted figures from database")
                
                if not result:
                    break
                
                images_data = []
                pil_images = []
                captions = []
                
                for row in result:
                    img_id, cid, file_id, page_num, img_index, minio_path, width, height, caption, figure_label = row
                    try:
                        image_bytes = self._download_image_from_minio(minio_path)
                        if image_bytes:
                            pil_image = Image.open(io.BytesIO(image_bytes))
                            pil_images.append(pil_image)
                            
                            img_caption = caption or figure_label or None
                            captions.append(img_caption)
                            
                            images_data.append({
                                'chunk_id': img_id,
                                'course_id': cid,
                                'file_id': file_id,
                                'page_number': page_num,
                                'image_index': img_index,
                                'minio_path': minio_path,
                                'caption': img_caption,
                                'image_type': 'extracted_figure'
                            })
                    except Exception as e:
                        logger.warning(f"⚠️ Failed to load image {img_id}: {e}")
                        continue
                
                if not pil_images:
                    logger.warning(f"⚠️ No images loaded from MinIO (skipped {len(result) - len(pil_images)} images)")
                    break
                
                logger.info(f"🔄 Generating SigLIP embeddings for {len(pil_images)} images...")
                embed_start = time.time()
                
                try:
                    embeddings = self.siglip_service.batch_embed_images(pil_images, captions, batch_size=batch_size)
                    embed_duration = round(time.time() - embed_start, 2)
                    logger.info(f"✅ Generated {len(embeddings)} SigLIP embeddings in {embed_duration}s")
                    
                    # Group by course
                    by_course = {}
                    for img_data, embedding in zip(images_data, embeddings):
                        # Validate embedding dimension (should be 768 for siglip_embedding field)
                        if embedding.shape[0] != 768:
                            logger.warning(f"⚠️ Invalid embedding dimension: {embedding.shape[0]}, expected 768. Fixing...")
                            if embedding.shape[0] > 768:
                                embedding = embedding[:768]
                            else:
                                # Pad with zeros
                                padding = np.zeros(768 - embedding.shape[0], dtype=np.float32)
                                embedding = np.concatenate([embedding, padding])
                        
                        cid = img_data['course_id']
                        if cid not in by_course:
                            by_course[cid] = []
                        
                        img_data['siglip_embedding'] = embedding.tolist()
                        img_data['chunk_text'] = img_data['caption'] or ''
                        by_course[cid].append(img_data)
                    
                    logger.info(f"💾 Inserting to Milvus ({len(by_course)} courses)...")
                    milvus_start = time.time()
                    img_ids = []
                    for cid, course_images in by_course.items():
                        logger.debug(f"   Inserting {len(course_images)} images to course_{cid}_chunks")
                        inserted_count = self.milvus_service.insert_image_vectors(
                            cid, course_images, embedding_type='siglip'
                        )
                        total_processed += inserted_count
                        img_ids.extend([img['chunk_id'] for img in course_images])
                    milvus_duration = round(time.time() - milvus_start, 2)
                    logger.info(f"✅ Inserted to Milvus in {milvus_duration}s")
                    
                    logger.debug(f"📝 Updating PostgreSQL flags for {len(img_ids)} images...")
                    update_query = text("""
                        UPDATE pdf_images 
                        SET siglip_embedding_generated = true,
                            milvus_id_siglip = 'inserted'
                        WHERE id = ANY(:img_ids)
                    """)
                    db.execute(update_query, {"img_ids": img_ids})
                    db.commit()
                    
                    batch_count += 1
                    batch_duration = round(time.time() - batch_start, 2)
                    
                    logger.info(
                        f"✅ Batch {batch_count}: {len(img_ids)} extracted figures | "
                        f"Total: {total_processed} | Duration: {batch_duration}s"
                    )
                    
                    total_items += len(images_data)
                
                except Exception as e:
                    logger.error(f"❌ Failed to process batch: {e}")
                    break
            
            duration = round(time.time() - start_time, 2)
            success_rate = (total_processed / total_items * 100) if total_items > 0 else 0.0
            
            logger.info(f"🎉 Extracted figures: {total_processed} processed in {batch_count} batches")
            
            return {
                'processed': total_processed,
                'batches': batch_count,
                'duration': duration,
                'success_rate': success_rate
            }
        
        except Exception as e:
            logger.error(f"❌ Extracted image processing failed: {e}")
            return {'processed': 0, 'batches': 0, 'duration': 0.0, 'success_rate': 0.0}
    
    def _download_image_from_minio(self, minio_path: str) -> Optional[bytes]:
        """Download image from MinIO"""
        try:
            parts = minio_path.split('/', 1)
            if len(parts) != 2:
                logger.error(f"Invalid MinIO path format: {minio_path}")
                return None
            
            bucket_name, object_name = parts
            
            try:
                from minio import Minio
                from config import settings
                
                client = Minio(
                    settings.MINIO_ENDPOINT,
                    access_key=settings.MINIO_ACCESS_KEY,
                    secret_key=settings.MINIO_SECRET_KEY,
                    secure=settings.MINIO_SECURE
                )
                
                response = client.get_object(bucket_name, object_name)
                image_bytes = response.read()
                response.close()
                response.release_conn()
                
                return image_bytes
                
            except ImportError:
                logger.warning("⚠️ MinIO client not available")
                return None
            except Exception as e:
                logger.error(f"❌ Failed to download from MinIO: {e}")
                return None
            
        except Exception as e:
            logger.error(f"❌ Failed to download image: {e}")
            return None
