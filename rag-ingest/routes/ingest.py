from fastapi import APIRouter, Depends, BackgroundTasks, Query
from sqlalchemy.orm import Session
from sqlalchemy import text
from database.session import get_db
from services.ingest_service import IngestService
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ingest", tags=["RAG Ingest"])
ingest_service = IngestService()

@router.post("/process")
async def trigger_ingest(
    course_id: int = Query(None),
    chunk_type: str = Query("all", regex="^(all|pdf|transcription|images)$"),  # Added 'images'
    background_tasks: BackgroundTasks = None,
    db: Session = Depends(get_db)
):
    """
    🚀 Trigger RAG Ingest Process
    
    Processes pending chunks (PDF, transcription, or images) and generates embeddings.
    
    **Query Parameters:**
    - `course_id`: Filter by specific course (optional)
    - `chunk_type`: 
      - `all`: Process all types (text + images)
      - `pdf`: PDF text chunks only
      - `transcription`: Audio transcription chunks only
      - `images`: Image embeddings only (full pages + extracted figures)
    """
    logger.info("=" * 80)
    logger.info(f"🚀 INGEST REQUEST RECEIVED")
    logger.info(f"   Course ID: {course_id if course_id else 'ALL COURSES'}")
    logger.info(f"   Chunk Type: {chunk_type}")
    logger.info("=" * 80)
    
    def run_ingest():
        try:
            if chunk_type == "images":
                # Process images only
                logger.info("🖼️ Processing images only...")
                results = ingest_service.process_all_images(db, course_id, "all")
                logger.info("=" * 80)
                logger.info(f"✅ IMAGE PROCESSING COMPLETED")
                logger.info(f"   Results: {results}")
                logger.info("=" * 80)
            elif chunk_type == "all":
                # Process text chunks first, then images
                logger.info("📚 Processing ALL (text + images)...")
                text_results = ingest_service.process_pending_chunks(db, "all", course_id)
                logger.info("")
                image_results = ingest_service.process_all_images(db, course_id, "all")
                logger.info("=" * 80)
                logger.info(f"✅ ALL PROCESSING COMPLETED")
                logger.info(f"   Text Results: {text_results}")
                logger.info(f"   Image Results: {image_results}")
                logger.info("=" * 80)
            else:
                # Process text chunks only
                logger.info(f"📄 Processing {chunk_type} chunks only...")
                results = ingest_service.process_pending_chunks(db, chunk_type, course_id)
                logger.info("=" * 80)
                logger.info(f"✅ TEXT PROCESSING COMPLETED")
                logger.info(f"   Results: {results}")
                logger.info("=" * 80)
        except Exception as e:
            logger.error("=" * 80)
            logger.error(f"❌ INGEST FAILED: {e}")
            logger.error("=" * 80, exc_info=True)
    
    background_tasks.add_task(run_ingest)
    return {"status": "started", "course_id": course_id, "type": chunk_type}

@router.get("/status")
async def get_status(course_id: int = Query(None), db: Session = Depends(get_db)):
    """
    📊 Get Ingest Status
    
    Check how many chunks/images are pending embedding for a course.
    
    **Returns:**
    - `pdf_pending`: Number of PDF chunks waiting
    - `trans_pending`: Number of transcription chunks waiting
    - `images_pending`: Number of images waiting (full pages + extracted figures)
    """
    try:
        if course_id:
            # Get text chunks pending
            pdf_pending = db.execute(
                text("SELECT COUNT(*) FROM pdf_chunks WHERE course_id = :cid AND embedding_generated = false"),
                {"cid": course_id}
            ).scalar() or 0
            
            trans_pending = db.execute(
                text("SELECT COUNT(*) FROM transcription_chunks WHERE course_id = :cid AND embedding_generated = false"),
                {"cid": course_id}
            ).scalar() or 0
            
            # Count pending images (with error handling for missing columns)
            full_pages_pending = 0
            extracted_pending = 0
            images_pending = 0
            
            try:
                # Try to count full pages (may fail if columns don't exist)
                result = db.execute(
                    text("""
                        SELECT COUNT(*) FROM pdf_images 
                        WHERE course_id = :cid 
                        AND image_type = 'full_page' 
                        AND (colpali_embedding_generated = false OR colpali_embedding_generated IS NULL)
                    """),
                    {"cid": course_id}
                ).scalar()
                full_pages_pending = result or 0
            except Exception as e:
                logger.warning(f"⚠️ Could not count full_pages_pending (columns may not exist): {e}")
                # Fallback: count all images of type full_page
                try:
                    result = db.execute(
                        text("SELECT COUNT(*) FROM pdf_images WHERE course_id = :cid AND image_type = 'full_page'"),
                        {"cid": course_id}
                    ).scalar()
                    full_pages_pending = result or 0
                except:
                    full_pages_pending = 0
            
            try:
                # Try to count extracted figures (may fail if columns don't exist)
                result = db.execute(
                    text("""
                        SELECT COUNT(*) FROM pdf_images 
                        WHERE course_id = :cid 
                        AND image_type = 'extracted_figure' 
                        AND (siglip_embedding_generated = false OR siglip_embedding_generated IS NULL)
                    """),
                    {"cid": course_id}
                ).scalar()
                extracted_pending = result or 0
            except Exception as e:
                logger.warning(f"⚠️ Could not count extracted_figures_pending (columns may not exist): {e}")
                # Fallback: count all images of type extracted_figure
                try:
                    result = db.execute(
                        text("SELECT COUNT(*) FROM pdf_images WHERE course_id = :cid AND image_type = 'extracted_figure'"),
                        {"cid": course_id}
                    ).scalar()
                    extracted_pending = result or 0
                except:
                    extracted_pending = 0
            
            images_pending = full_pages_pending + extracted_pending
            
            return {
                "course_id": course_id,
                "pdf_pending": pdf_pending,
                "trans_pending": trans_pending,
                "images_pending": images_pending,
                "full_pages_pending": full_pages_pending,
                "extracted_figures_pending": extracted_pending
            }
        
        return {"message": "Provide course_id"}
    except Exception as e:
        logger.error(f"❌ Failed to get ingest status: {e}", exc_info=True)
        # Return safe defaults
        return {
            "course_id": course_id,
            "pdf_pending": 0,
            "trans_pending": 0,
            "images_pending": 0,
            "full_pages_pending": 0,
            "extracted_figures_pending": 0,
            "error": str(e)
        }


@router.post("/process/images")
async def trigger_image_ingest(
    course_id: int = Query(None),
    image_type: str = Query("all", regex="^(all|full_pages|extracted_figures)$"),
    background_tasks: BackgroundTasks = None,
    db: Session = Depends(get_db)
):
    """
    🖼️ Process Image Embeddings
    
    Generate embeddings for images (full page screenshots or extracted figures).
    
    **Query Parameters:**
    - `course_id`: Filter by specific course (optional)
    - `image_type`: 
      - `all`: Process both full pages and extracted figures
      - `full_pages`: Full page screenshots only (ColPali)
      - `extracted_figures`: Extracted figures only (SigLIP)
    """
    logger.info(f"🖼️ Image ingest triggered: course_id={course_id}, type={image_type}")
    
    def run_image_ingest():
        try:
            if image_type == "full_pages":
                results = ingest_service.process_full_page_images(db, course_id)
                logger.info(f"✅ Full page images processed: {results}")
            elif image_type == "extracted_figures":
                results = ingest_service.process_extracted_images(db, course_id)
                logger.info(f"✅ Extracted figures processed: {results}")
            else:  # all
                results = ingest_service.process_all_images(db, course_id, "all")
                logger.info(f"✅ All images processed: {results}")
        except Exception as e:
            logger.error(f"❌ Image processing failed: {e}", exc_info=True)
    
    background_tasks.add_task(run_image_ingest)
    return {"status": "started", "course_id": course_id, "image_type": image_type}
