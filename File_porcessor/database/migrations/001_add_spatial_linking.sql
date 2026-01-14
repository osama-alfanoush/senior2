-- ============================================
-- Migration: Add Spatial Image-Text Linking
-- Version: 1.0.0
-- Date: 2025-12-31
-- ============================================

BEGIN;

-- Add spatial columns to pdf_chunks
ALTER TABLE pdf_chunks 
ADD COLUMN IF NOT EXISTS bbox JSONB,
ADD COLUMN IF NOT EXISTS associated_image_ids INTEGER[] DEFAULT '{}',
ADD COLUMN IF NOT EXISTS has_nearby_images BOOLEAN DEFAULT FALSE,
ADD COLUMN IF NOT EXISTS image_association_metadata JSONB DEFAULT '{}';

-- Add spatial columns to pdf_images  
ALTER TABLE pdf_images 
ADD COLUMN IF NOT EXISTS bbox JSONB,
ADD COLUMN IF NOT EXISTS associated_chunk_ids INTEGER[] DEFAULT '{}',
ADD COLUMN IF NOT EXISTS primary_chunk_id INTEGER,
ADD COLUMN IF NOT EXISTS association_confidence FLOAT DEFAULT 0.0;

-- Create indexes for performance
CREATE INDEX IF NOT EXISTS idx_pdf_chunks_bbox ON pdf_chunks USING GIN (bbox);
CREATE INDEX IF NOT EXISTS idx_pdf_chunks_has_images ON pdf_chunks(file_id, has_nearby_images) WHERE has_nearby_images = TRUE;
CREATE INDEX IF NOT EXISTS idx_pdf_chunks_page_bbox ON pdf_chunks(file_id, page_number) WHERE bbox IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_pdf_images_bbox ON pdf_images USING GIN (bbox);
CREATE INDEX IF NOT EXISTS idx_pdf_images_primary_chunk ON pdf_images(primary_chunk_id) WHERE primary_chunk_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_pdf_images_page_bbox ON pdf_images(file_id, page_number) WHERE bbox IS NOT NULL;

-- Add comments for documentation
COMMENT ON COLUMN pdf_chunks.bbox IS 'Text block bounding box: {"x0": float, "y0": float, "x1": float, "y1": float, "page": int}';
COMMENT ON COLUMN pdf_chunks.associated_image_ids IS 'Array of pdf_images.id that are spatially near this chunk';
COMMENT ON COLUMN pdf_chunks.has_nearby_images IS 'Quick filter: does this chunk have nearby images?';
COMMENT ON COLUMN pdf_chunks.image_association_metadata IS 'Association details: {"image_id": {"distance": float, "type": "spatial|caption|reference", "confidence": float}}';

COMMENT ON COLUMN pdf_images.bbox IS 'Image bounding box: {"x0": float, "y0": float, "x1": float, "y1": float, "page": int}';
COMMENT ON COLUMN pdf_images.associated_chunk_ids IS 'Array of pdf_chunks.id near this image, ordered by relevance';
COMMENT ON COLUMN pdf_images.primary_chunk_id IS 'The most relevant chunk for this image';
COMMENT ON COLUMN pdf_images.association_confidence IS 'Confidence score (0.0-1.0) for primary chunk association';

-- Verify migration
DO $$
DECLARE
    chunks_count INTEGER;
    images_count INTEGER;
BEGIN
    SELECT COUNT(*) INTO chunks_count FROM information_schema.columns 
    WHERE table_name = 'pdf_chunks' AND column_name IN ('bbox', 'associated_image_ids', 'has_nearby_images', 'image_association_metadata');
    
    SELECT COUNT(*) INTO images_count FROM information_schema.columns 
    WHERE table_name = 'pdf_images' AND column_name IN ('bbox', 'associated_chunk_ids', 'primary_chunk_id', 'association_confidence');
    
    IF chunks_count = 4 AND images_count = 4 THEN
        RAISE NOTICE '✅ Migration successful: All columns added';
    ELSE
        RAISE EXCEPTION '❌ Migration failed: Expected 8 columns, found %', chunks_count + images_count;
    END IF;
END $$;

COMMIT;

-- ============================================
-- End of Migration
-- ============================================
