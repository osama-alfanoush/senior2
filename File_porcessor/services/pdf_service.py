"""
PDF Service - Complete PDF Processing Pipeline with Text Blocks Fix
Features:
- Dual-track processing (Text + Images)
- Arabic text support with auto-fixing
- Page-aware chunking with spatial linking
- Complete CRUD operations
- MinIO integration
- Fixed: Extracts text from text_blocks when text field is empty
"""
import logging
import time
import re
from typing import Optional, Dict, List
from fastapi import UploadFile
from sqlalchemy.orm import Session

from models.pdf import PDFChunk, PDFMetadata, PDFImage
from schemas.pdf import PDFExtractionResult
from repositories.pdf_repository import (
    FileRepository, PDFMetadataRepository, PDFChunkRepository, PDFImageRepository
)
from services.text_extraction_service import get_text_extraction_service
from services.image_processing_service import ImageProcessingService
from services.image_text_linker import get_image_text_linker
from services.minio_client import get_minio_client
from config import settings

logger = logging.getLogger(__name__)

# ============================================
# Exceptions
# ============================================

class PDFProcessingError(Exception):
    """Raised when PDF processing fails"""
    pass

# ============================================
# Main Service Class
# ============================================

class PDFService:
    
    def __init__(self, db: Session):
        self.db = db
        
        # Repositories
        self.file_repo = FileRepository(db)
        self.metadata_repo = PDFMetadataRepository(db)
        self.chunk_repo = PDFChunkRepository(db)
        self.image_repo = PDFImageRepository(db)
        
        # External services
        self.minio_client = get_minio_client()
        self.text_extraction = get_text_extraction_service()
        self.image_service = ImageProcessingService()
        self.image_text_linker = get_image_text_linker()
        
        logger.info("✅ PDFService initialized with spatial linking")
    
    # ============================================
    # Main Processing Methods
    # ============================================
    
    async def process_pdf_file(
        self,
        course_id: int,
        pdf_file: UploadFile,
        uploaded_by: Optional[int] = None,
        create_chunks: bool = True,
        chunk_size: int = 2000
    ) -> PDFExtractionResult:
        start_time = time.time()
        
        try:
            logger.info(f"📄 Processing PDF: {pdf_file.filename} for course {course_id}")
            
            # Read and validate file
            pdf_file.file.seek(0)
            file_content = await pdf_file.read()
            file_size = len(file_content)
            
            if not self._is_valid_pdf(file_content):
                raise PDFProcessingError("Invalid PDF file format")
            
            if file_size > settings.MAX_PDF_SIZE_MB * 1024 * 1024:
                raise PDFProcessingError(
                    f"File too large: {file_size / (1024*1024):.2f}MB "
                    f"(max: {settings.MAX_PDF_SIZE_MB}MB)"
                )
            
            # STEP 1: Upload to MinIO and create file record
            bucket_name = f"course-{course_id:03d}"
            object_name = f"pdf/{pdf_file.filename}"
            minio_path = f"{bucket_name}/{object_name}"
            
            upload_success = self.minio_client.upload_file(
                bucket_name=bucket_name,
                object_name=object_name,
                file_data=file_content,
                content_type="application/pdf"
            )
            
            if not upload_success:
                raise PDFProcessingError("Failed to upload file to MinIO")
            
            file_record = self.file_repo.create({
                'course_id': course_id,
                'filename': pdf_file.filename or "document.pdf",
                'file_type': 'pdf',
                'file_size': file_size,
                'minio_path': minio_path,
                'uploaded_by': uploaded_by
            })
            file_id = file_record.id
            logger.info(f"✅ File uploaded to MinIO and DB: ID {file_id}")
            
            # STEP 2: Extract text with bboxes
            text_result = await self.text_extraction.extract_text_robust(file_content)
            
            if not text_result.get("success"):
                raise PDFProcessingError(
                    f"Text extraction failed: {text_result.get('error', 'Unknown error')}"
                )
            
            extracted_text = text_result["text"]
            pages_data = text_result.get("pages", [])
            is_arabic = text_result['metadata'].get('is_arabic', False)
            was_repaired = text_result['metadata'].get('was_repaired', False)
            arabic_pages_fixed = text_result['metadata'].get('arabic_pages_fixed', 0)
            avg_confidence = text_result['metadata'].get('avg_processing_confidence', 0.0)
            
            logger.info(
                f"✅ Text extracted: {len(extracted_text)} chars, "
                f"method: {text_result['metadata']['extraction_method']}, "
                f"quality: {text_result['metadata']['quality_score']:.3f}, "
                f"arabic: {is_arabic}, pages_fixed: {arabic_pages_fixed}, "
                f"confidence: {avg_confidence:.3f}"
            )
            
            # ✅ DEBUG: Log pages_data structure
            logger.info(f"🔍 DEBUG: pages_data type: {type(pages_data)}, length: {len(pages_data) if pages_data else 0}")
            if pages_data and len(pages_data) > 0:
                logger.info(f"🔍 DEBUG: First page keys: {list(pages_data[0].keys()) if isinstance(pages_data[0], dict) else 'Not a dict'}")
                logger.info(f"🔍 DEBUG: First page sample: {str(pages_data[0])[:300]}")
            else:
                logger.warning(f"⚠️ DEBUG: pages_data is EMPTY! Cannot create page-aware chunks")
            
            # STEP 3: Create page-aware chunks for RAG
            chunk_records = []
            chunk_count = 0
            
            # ✅ DEBUG: Log chunking decision
            logger.info(f"🔍 Chunking check: create_chunks={create_chunks}, "
                       f"extracted_text_length={len(extracted_text) if extracted_text else 0}, "
                       f"pages_data_length={len(pages_data) if pages_data else 0}")
            
            if create_chunks and extracted_text and pages_data:
                chunk_objects = []
                chunk_idx = 0
                
                logger.info(f"📄 Starting page-aware chunking for {len(pages_data)} pages")
                
                # ✅ Chunk per-page to preserve page_number and spatial info
                for idx, page in enumerate(pages_data):
                    # ✅ HANDLE DIFFERENT PAGE KEY FORMATS
                    page_num = page.get('page_num') or page.get('page_number') or page.get('page') or (idx + 1)
                    
                    # ✅ FIX: Extract text from text_blocks if 'text' field is empty
                    page_text = page.get('text', '').strip()
                    
                    if not page_text and 'text_blocks' in page:
                        # Text is in text_blocks, extract it
                        text_blocks = page['text_blocks']
                        page_text = ' '.join(
                            block.get('text', '') 
                            for block in text_blocks 
                            if isinstance(block, dict) and block.get('text')
                        ).strip()
                    
                    # ✅ DEBUG: Log first 3 pages in detail
                    if idx < 3:
                        logger.info(f"🔍 Page {page_num}: text_length={len(page_text)}, "
                                   f"has_text_blocks={bool(page.get('text_blocks'))}, "
                                   f"text_blocks_count={len(page.get('text_blocks', []))}")
                        if page_text:
                            logger.info(f"🔍 Page {page_num} text preview: {page_text[:100]}")
                    
                    if not page_text or len(page_text) < 50:
                        logger.debug(f"⏭️ Skipping page {page_num}: insufficient text ({len(page_text)} chars)")
                        continue
                    
                    # Chunk this page's text
                    page_chunks = self._sentence_aware_chunking(
                        text=page_text,
                        max_chars=chunk_size,
                        overlap=200
                    )
                    
                    logger.debug(f"📄 Page {page_num}: created {len(page_chunks)} chunks")
                    
                    # Create chunk objects with page_number
                    for chunk_text in page_chunks:
                        chunk_objects.append(PDFChunk(
                            file_id=file_id,
                            course_id=course_id,
                            chunk_text=chunk_text,
                            chunk_index=chunk_idx,
                            page_number=page_num,        # ✅ Now has page number!
                            bbox=None,                   # Can enhance later with text_blocks
                            milvus_vector_id=None,
                            embedding_generated=False
                        ))
                        chunk_idx += 1
                
                if chunk_objects:
                    chunk_records = self.chunk_repo.create_batch(chunk_objects)
                    chunk_count = len(chunk_records)
                    logger.info(f"✅ Created {chunk_count} page-aware chunks from {len(pages_data)} pages")
                else:
                    logger.error(f"❌ NO CHUNKS CREATED! Check pages_data format. Processed {len(pages_data)} pages but generated 0 chunk objects")
            else:
                logger.warning(f"⚠️ Chunking skipped: create_chunks={create_chunks}, "
                             f"extracted_text_chars={len(extracted_text) if extracted_text else 0}, "
                             f"pages_data_count={len(pages_data) if pages_data else 0}")
            
            # STEP 4: Process images
            image_results = await self._process_images(
                pdf_content=file_content,
                file_id=file_id,
                course_id=course_id,
                pages_text=pages_data,
                full_text=extracted_text
            )
            
            image_records = image_results.get('image_records', [])
            
            # ✨ STEP 5: SPATIAL IMAGE-TEXT LINKING
            if chunk_records and image_records:
                try:
                    logger.info(f"🔗 Starting spatial image-text linking...")
                    logger.info(f"   Chunks: {len(chunk_records)}, Images: {len(image_records)}")
                    
                    # ✅ Use correct parameter order
                    linked_chunks, linked_images = self.image_text_linker.link_images_to_chunks(
                        chunk_records=chunk_records,     # ✅ First parameter
                        image_records=image_records,     # ✅ Second parameter
                        pages_data=pages_data            # ✅ Third parameter
                    )
                    
                    # ✅ Update chunks with image associations
                    for chunk in linked_chunks:
                        if chunk.has_nearby_images:
                            self.chunk_repo.update(chunk)
                    
                    # ✅ Update images with chunk associations
                    for image in linked_images:
                        if image.primary_chunk_id is not None:
                            self.image_repo.update(image)
                    
                    linked_chunks_count = sum(1 for c in linked_chunks if c.has_nearby_images)
                    linked_images_count = sum(1 for i in linked_images if i.primary_chunk_id is not None)
                    
                    logger.info(f"✅ Spatial linking complete: {linked_images_count} images → {linked_chunks_count} chunks")
                    
                except Exception as e:
                    logger.error(f"⚠️ Spatial linking failed: {e}", exc_info=True)
            else:
                logger.info(f"⏭️ Skipping spatial linking (chunks: {len(chunk_records)}, images: {len(image_records)})")
            
            # STEP 6: Save PDF metadata
            metadata = PDFMetadata(
                file_id=file_id,
                page_count=text_result['metadata']['total_pages'],
                extraction_method=text_result['metadata']['extraction_method'],
                extraction_quality=self._quality_to_label(text_result['metadata']['quality_score']),
                has_images=image_results['total'] > 0,
                has_tables=text_result['metadata'].get('has_tables', False),
                language='ar' if is_arabic else 'en',
                total_chunks=chunk_count
            )
            metadata_record = self.metadata_repo.create(metadata)
            
            processing_time = time.time() - start_time
            
            logger.info(
                f"✅ PDF processing complete in {processing_time:.2f}s: "
                f"File ID: {file_id}, Pages: {metadata.page_count}, "
                f"Chunks: {chunk_count}, Images: {image_results['total']}"
            )
            
            return PDFExtractionResult(
                file_id=file_id,
                course_id=course_id,
                filename=pdf_file.filename,
                page_count=metadata.page_count,
                total_chunks=chunk_count,
                extraction_method=metadata.extraction_method,
                extraction_quality=metadata.extraction_quality,
                processing_time=processing_time,
                metadata_id=metadata_record.id
            )
            
        except PDFProcessingError:
            raise
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ PDF processing failed after {processing_time:.2f}s: {e}")
            raise PDFProcessingError(f"PDF processing failed: {str(e)}")
    
    async def reprocess_pdf(
        self,
        file_id: int,
        pdf_content: bytes,
        create_chunks: bool = True,
        chunk_size: int = 2000
    ) -> Dict:
        try:
            logger.info(f"⚙️ Re-processing PDF file {file_id}")
            start_time = time.time()
            
            file_record = self.file_repo.get_by_id(file_id)
            if not file_record:
                raise PDFProcessingError(f"File {file_id} not found")
            
            course_id = file_record.course_id
            
            # Delete old data
            self.chunk_repo.delete_by_file_id(file_id)
            self.image_repo.delete_by_file_id(file_id)
            self.metadata_repo.delete(file_id)
            logger.info(f"✅ Deleted old data for file {file_id}")
            
            # Extract text
            text_result = await self.text_extraction.extract_text_robust(pdf_content)
            
            if not text_result.get("success"):
                raise PDFProcessingError("Text extraction failed during reprocessing")
            
            extracted_text = text_result["text"]
            pages_data = text_result.get("pages", [])
            is_arabic = text_result['metadata'].get('is_arabic', False)
            
            # Create new page-aware chunks
            chunk_records = []
            chunk_count = 0
            
            if create_chunks and extracted_text and pages_data:
                chunk_objects = []
                chunk_idx = 0
                
                # ✅ Chunk per-page to preserve page_number
                for idx, page in enumerate(pages_data):
                    page_num = page.get('page_num') or page.get('page_number') or page.get('page') or (idx + 1)
                    
                    # ✅ FIX: Extract from text_blocks if needed
                    page_text = page.get('text', '').strip()
                    
                    if not page_text and 'text_blocks' in page:
                        text_blocks = page['text_blocks']
                        page_text = ' '.join(
                            block.get('text', '') 
                            for block in text_blocks 
                            if isinstance(block, dict) and block.get('text')
                        ).strip()
                    
                    if not page_text or len(page_text) < 50:
                        continue
                    
                    # Chunk this page's text
                    page_chunks = self._sentence_aware_chunking(
                        text=page_text,
                        max_chars=chunk_size,
                        overlap=200
                    )
                    
                    # Create chunk objects with page_number
                    for chunk_text in page_chunks:
                        chunk_objects.append(PDFChunk(
                            file_id=file_id,
                            course_id=course_id,
                            chunk_text=chunk_text,
                            chunk_index=chunk_idx,
                            page_number=page_num,        # ✅ Now has page number!
                            bbox=None,
                            milvus_vector_id=None,
                            embedding_generated=False
                        ))
                        chunk_idx += 1
                
                if chunk_objects:
                    chunk_records = self.chunk_repo.create_batch(chunk_objects)
                    chunk_count = len(chunk_records)
                    logger.info(f"✅ Created {chunk_count} page-aware chunks")
            
            # Re-process images
            image_results = await self._process_images(
                pdf_content=pdf_content,
                file_id=file_id,
                course_id=course_id,
                pages_text=pages_data,
                full_text=extracted_text
            )
            
            image_records = image_results.get('image_records', [])
            
            # ✨ Re-link images to chunks
            if chunk_records and image_records:
                try:
                    logger.info(f"🔗 Re-linking images to chunks...")
                    
                    linked_chunks, linked_images = self.image_text_linker.link_images_to_chunks(
                        chunk_records=chunk_records,
                        image_records=image_records,
                        pages_data=pages_data
                    )
                    
                    for chunk in linked_chunks:
                        if chunk.has_nearby_images:
                            self.chunk_repo.update(chunk)
                    
                    for image in linked_images:
                        if image.primary_chunk_id is not None:
                            self.image_repo.update(image)
                    
                    logger.info(f"✅ Re-linking complete")
                    
                except Exception as e:
                    logger.error(f"⚠️ Re-linking failed: {e}", exc_info=True)
            
            # Create new metadata
            metadata = PDFMetadata(
                file_id=file_id,
                page_count=text_result['metadata']['total_pages'],
                extraction_method=text_result['metadata']['extraction_method'],
                extraction_quality=self._quality_to_label(text_result['metadata']['quality_score']),
                has_images=image_results['total'] > 0,
                has_tables=text_result['metadata'].get('has_tables', False),
                language='ar' if is_arabic else 'en',
                total_chunks=chunk_count
            )
            metadata_record = self.metadata_repo.create(metadata)
            
            processing_time = time.time() - start_time
            
            logger.info(f"✅ Re-processing complete in {processing_time:.2f}s")
            
            return {
                'file_id': file_id,
                'page_count': metadata.page_count,
                'total_chunks': chunk_count,
                'extraction_method': metadata.extraction_method,
                'extraction_quality': metadata.extraction_quality,
                'images': image_results,
                'processing_time': processing_time,
                'metadata_id': metadata_record.id
            }
            
        except Exception as e:
            logger.error(f"❌ Re-processing failed for file {file_id}: {e}")
            raise PDFProcessingError(f"Re-processing failed: {str(e)}")
    
    # ============================================
    # Image Processing
    # ============================================
    
    async def _process_images(
        self,
        pdf_content: bytes,
        file_id: int,
        course_id: int,
        pages_text: List[Dict],
        full_text: str
    ) -> Dict:
        """Process all images from PDF"""
        image_results = {'full_pages': 0, 'extracted_figures': 0, 'total': 0, 'image_records': []}
        image_records = []
        
        try:
            # STEP 1: Generate full page screenshots
            try:
                page_images = await self.image_service.generate_page_screenshots(
                    pdf_content, dpi=150
                )
                
                if page_images:
                    page_paths = await self.image_service.save_images_to_minio(
                        images=page_images,
                        course_id=course_id,
                        file_id=file_id,
                        folder='full_pages'
                    )
                    
                    for img_data, minio_path in zip(page_images, page_paths):
                        img_record = PDFImage(
                            file_id=file_id,
                            course_id=course_id,
                            page_number=img_data['page_num'],
                            image_index=0,
                            image_type='full_page',
                            minio_path=minio_path,
                            file_size=img_data['file_size'],
                            image_width=img_data['width'],
                            image_height=img_data['height'],
                            bbox=img_data.get('bbox'),
                            colpali_embedding_generated=False,
                            siglip_embedding_generated=False,
                            text_embedding_generated=False
                        )
                        image_records.append(img_record)
                    
                    image_results['full_pages'] = len(page_images)
                    logger.info(f"✅ Processed {len(page_images)} full page screenshots")
            except Exception as e:
                logger.warning(f"⚠️ Failed to process full page screenshots: {e}")
            
            # STEP 2: Extract embedded figures
            try:
                extracted_images = await self.image_service.extract_embedded_images(pdf_content)
                
                if extracted_images:
                    for img_data in extracted_images:
                        page_num = img_data['page_num']
                        
                        # ✅ FIX: Handle text_blocks when getting page_text
                        page_dict = next(
                            (p for p in pages_text if p.get('page_num', p.get('page_number', p.get('page'))) == page_num),
                            {}
                        )
                        
                        page_text = page_dict.get('text', '').strip()
                        if not page_text and 'text_blocks' in page_dict:
                            page_text = ' '.join(
                                block.get('text', '') 
                                for block in page_dict['text_blocks'] 
                                if isinstance(block, dict) and block.get('text')
                            ).strip()
                        
                        context = await self.image_service.extract_image_context(
                            full_text=full_text,
                            page_text=page_text,
                            image_bbox=img_data['bbox'],
                            page_num=page_num
                        )
                        
                        img_type = await self.image_service.determine_image_type(
                            img_data['image'],
                            context
                        )
                        
                        img_data['context'] = context
                        img_data['detected_type'] = img_type
                    
                    figure_paths = await self.image_service.save_images_to_minio(
                        images=extracted_images,
                        course_id=course_id,
                        file_id=file_id,
                        folder='extracted'
                    )
                    
                    for img_data, minio_path in zip(extracted_images, figure_paths):
                        context = img_data.get('context', {})
                        img_record = PDFImage(
                            file_id=file_id,
                            course_id=course_id,
                            page_number=img_data['page_num'],
                            image_index=img_data['image_index'],
                            image_type='extracted_figure',
                            minio_path=minio_path,
                            file_size=img_data['file_size'],
                            image_width=img_data['size'][0],
                            image_height=img_data['size'][1],
                            bbox=img_data.get('bbox'),
                            figure_label=context.get('figure_label'),
                            caption=context.get('caption'),
                            surrounding_text=context.get('surrounding_text'),
                            detected_type=img_data.get('detected_type'),
                            colpali_embedding_generated=False,
                            siglip_embedding_generated=False,
                            text_embedding_generated=False
                        )
                        image_records.append(img_record)
                    
                    image_results['extracted_figures'] = len(extracted_images)
                    logger.info(f"✅ Processed {len(extracted_images)} extracted figures")
            except Exception as e:
                logger.warning(f"⚠️ Failed to extract embedded images: {e}")
            
            # STEP 3: Save image records to database
            if image_records:
                saved_images = self.image_repo.create_batch(image_records)
                image_results['image_records'] = saved_images
                logger.info(f"✅ Saved {len(saved_images)} image records to database")
            
            image_results['total'] = image_results['full_pages'] + image_results['extracted_figures']
            return image_results
            
        except Exception as e:
            logger.error(f"❌ Image processing failed: {e}")
            return {'full_pages': 0, 'extracted_figures': 0, 'total': 0, 'image_records': []}
    
    # ============================================
    # Chunking Methods
    # ============================================
    
    def _sentence_aware_chunking(
        self,
        text: str,
        max_chars: int = 2000,
        overlap: int = 200
    ) -> List[str]:
        """Smart chunking with sentence boundaries"""
        chunks = []
        sections = self._split_by_sections(text)
        
        for section in sections:
            section = section.strip()
            if not section:
                continue
            
            if len(section) <= max_chars * 1.5:
                if len(section) >= 50:
                    chunks.append(section)
            else:
                sub_chunks = self._split_with_overlap(section, max_chars, overlap)
                chunks.extend(sub_chunks)
        
        return chunks
    
    def _split_by_sections(self, text: str) -> List[str]:
        """Split text into logical sections"""
        sections = []
        slide_pattern = r'\s*\n\s+\n\s*|\n{3,}|(?=\d{1,2}\s*\n\s+\n)'
        raw_sections = re.split(slide_pattern, text)
        
        for section in raw_sections:
            section = section.strip()
            if not section:
                continue
            
            if len(section) > 2000:
                para_pattern = r'\n\s*\n|\n(?=[\u2022•▪►▸])|(?<=\.)\n(?=[A-Z\u0600-\u06FF])'
                paragraphs = re.split(para_pattern, section)
                
                current_group = ""
                for para in paragraphs:
                    para = para.strip()
                    if not para:
                        continue
                    
                    if len(current_group) + len(para) < 1500:
                        current_group += para + "\n\n"
                    else:
                        if current_group.strip():
                            sections.append(current_group.strip())
                        current_group = para + "\n\n"
                
                if current_group.strip():
                    sections.append(current_group.strip())
            else:
                sections.append(section)
        
        return sections
    
    def _split_with_overlap(
        self,
        text: str,
        chunk_size: int,
        overlap: int
    ) -> List[str]:
        """Split text with overlap preservation"""
        chunks = []
        sentence_pattern = r'(?<=[.!?،؟])\s+|(?<=\n)\s*'
        sentences = re.split(sentence_pattern, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return self._word_based_split(text, chunk_size, overlap)
        
        current_chunk = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                
                if overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
                    space_idx = overlap_text.find(' ')
                    if space_idx > 0:
                        overlap_text = overlap_text[space_idx + 1:]
                    current_chunk = overlap_text + " " + sentence + " "
                else:
                    current_chunk = sentence + " "
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _word_based_split(
        self,
        text: str,
        chunk_size: int,
        overlap: int
    ) -> List[str]:
        """Fallback: word-based splitting"""
        chunks = []
        words = text.split()
        current = []
        current_len = 0
        
        for word in words:
            if current_len + len(word) + 1 > chunk_size and current:
                chunks.append(' '.join(current))
                overlap_words = current[-(overlap // 10):] if len(current) > overlap // 10 else []
                current = overlap_words + [word]
                current_len = sum(len(w) + 1 for w in current)
            else:
                current.append(word)
                current_len += len(word) + 1
        
        if current:
            chunks.append(' '.join(current))
        
        return chunks
    
    # ============================================
    # Retrieval Methods
    # ============================================
    
    def get_file_by_id(self, file_id: int):
        """Get file record by ID"""
        return self.file_repo.get_by_id(file_id)
    
    def get_files_by_course(self, course_id: int):
        """Get all PDF files for a course"""
        return self.file_repo.get_by_course_id(course_id, file_type='pdf')
    
    def get_chunks_by_file(self, file_id: int) -> List[PDFChunk]:
        """Get all chunks for a file"""
        return self.chunk_repo.get_by_file_id(file_id)
    
    def get_chunks_by_page(self, file_id: int, page_number: int) -> List[PDFChunk]:
        """Get chunks for specific page"""
        all_chunks = self.chunk_repo.get_by_file_id(file_id)
        return [c for c in all_chunks if c.page_number == page_number]
    
    def get_metadata_by_file(self, file_id: int) -> Optional[PDFMetadata]:
        """Get metadata for a file"""
        return self.metadata_repo.get_by_file_id(file_id)
    
    def get_images_by_file(self, file_id: int) -> List[PDFImage]:
        """Get all images for a file"""
        return self.image_repo.get_by_file_id(file_id)
    
    # ============================================
    # MinIO Operations
    # ============================================
    
    def download_pdf_from_minio(self, file_id: int) -> Optional[bytes]:
        """Download PDF file from MinIO"""
        try:
            file_record = self.file_repo.get_by_id(file_id)
            if not file_record:
                logger.error(f"File {file_id} not found in database")
                return None
            
            minio_path = file_record.minio_path
            parts = minio_path.split('/', 1)
            
            if len(parts) != 2:
                logger.error(f"Invalid MinIO path format: {minio_path}")
                return None
            
            bucket_name, object_name = parts
            file_data = self.minio_client.download_file(bucket_name, object_name)
            
            if file_data:
                logger.info(f"✅ Downloaded PDF {file_id} from MinIO ({len(file_data)} bytes)")
            else:
                logger.warning(f"⚠️ Failed to download PDF {file_id} from MinIO")
            
            return file_data
            
        except Exception as e:
            logger.error(f"❌ Failed to download PDF {file_id} from MinIO: {e}")
            return None
    
    def get_file_download_url(
        self,
        file_id: int,
        expires_seconds: int = 3600
    ) -> Optional[str]:
        """Generate presigned download URL for PDF"""
        try:
            file_record = self.file_repo.get_by_id(file_id)
            if not file_record:
                logger.error(f"File {file_id} not found")
                return None
            
            parts = file_record.minio_path.split('/', 1)
            if len(parts) != 2:
                logger.error(f"Invalid MinIO path: {file_record.minio_path}")
                return None
            
            bucket_name, object_name = parts
            
            url = self.minio_client.get_presigned_url(
                bucket_name=bucket_name,
                object_name=object_name,
                expires=expires_seconds
            )
            
            if url:
                logger.info(f"✅ Generated download URL for file {file_id} (expires: {expires_seconds}s)")
            
            return url
            
        except Exception as e:
            logger.error(f"❌ Failed to generate download URL for file {file_id}: {e}")
            return None
    
    # ============================================
    # Delete Operations
    # ============================================
    
    def delete_pdf_complete(self, file_id: int) -> bool:
        """Complete deletion: MinIO + Database"""
        try:
            logger.info(f"🗑️  Starting complete deletion for PDF file {file_id}")
            
            file_record = self.file_repo.get_by_id(file_id)
            if not file_record:
                logger.warning(f"⚠️ File {file_id} not found in database")
                return False
            
            # Delete images from MinIO
            images = self.image_repo.get_by_file_id(file_id)
            deleted_images_count = 0
            
            for img in images:
                if img.minio_path:
                    parts = img.minio_path.split('/', 1)
                    if len(parts) == 2:
                        img_bucket, img_object = parts
                        if self.minio_client.delete_file(img_bucket, img_object):
                            deleted_images_count += 1
                        else:
                            logger.warning(f"⚠️ Failed to delete image: {img.minio_path}")
            
            if images:
                logger.info(f"✅ Deleted {deleted_images_count}/{len(images)} images from MinIO")
            
            # Delete PDF from MinIO
            if file_record.minio_path:
                parts = file_record.minio_path.split('/', 1)
                if len(parts) == 2:
                    pdf_bucket, pdf_object = parts
                    if self.minio_client.delete_file(pdf_bucket, pdf_object):
                        logger.info(f"✅ Deleted PDF file from MinIO: {pdf_object}")
                    else:
                        logger.warning(f"⚠️ Failed to delete PDF from MinIO: {file_record.minio_path}")
            
            # Delete from database
            self.chunk_repo.delete_by_file_id(file_id)
            logger.info(f"✅ Deleted chunks for file {file_id}")
            
            self.image_repo.delete_by_file_id(file_id)
            logger.info(f"✅ Deleted {len(images)} image records")
            
            metadata_deleted = self.metadata_repo.delete(file_id)
            if metadata_deleted:
                logger.info(f"✅ Deleted metadata for file {file_id}")
            
            file_deleted = self.file_repo.delete(file_id)
            if file_deleted:
                logger.info(f"✅ Deleted file record {file_id}")
            else:
                logger.warning(f"⚠️ Failed to delete file record {file_id}")
                return False
            
            logger.info(f"✅ Complete deletion successful for PDF file {file_id}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to delete PDF file {file_id}: {e}")
            return False
    
    # ============================================
    # Helper Methods
    # ============================================
    
    def _is_valid_pdf(self, file_content: bytes) -> bool:
        """Check if file is valid PDF"""
        return file_content.startswith(b"%PDF")
    
    def _is_arabic_dominant(self, text: str) -> bool:
        """Check if text is primarily Arabic"""
        if not text:
            return False
        
        arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
        total_alpha = sum(1 for c in text if c.isalpha() or '\u0600' <= c <= '\u06FF')
        
        return (arabic_chars / max(total_alpha, 1)) > 0.5 if total_alpha > 0 else False
    
    def _quality_to_label(self, score: float) -> str:
        """Convert quality score to label"""
        if score >= 0.7:
            return 'high'
        elif score >= 0.4:
            return 'medium'
        else:
            return 'low'

# ============================================
# Service Factory
# ============================================

def get_pdf_service(db: Session) -> PDFService:
    """
    Get or create PDF service instance
    
    Note: Creates new instance per request to ensure proper
    database session management
    
    Args:
        db: SQLAlchemy database session
    
    Returns:
        PDFService instance
    """
    return PDFService(db)
