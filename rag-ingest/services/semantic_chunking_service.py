"""
Semantic Chunking Service for RAG Ingest
Operates on already-extracted text chunks to create semantically coherent chunks
"""

import re
import logging
from typing import List, Dict, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class SemanticChunkingService:
    """
    Re-chunks text using semantic similarity for better RAG retrieval.
    Groups sentences by semantic similarity to create coherent chunks.
    """
    
    def __init__(self, model_name: str = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'):
        """
        Initialize semantic chunking service
        
        Args:
            model_name: Sentence transformer model for embeddings
        """
        logger.info("📦 Loading semantic embedding model for chunking...")
        try:
            self.embedding_model = SentenceTransformer(
                model_name,
                device='cpu'  # Change to 'cuda' if you have GPU VRAM
            )
            logger.info(f"✅ Semantic chunking service initialized with model: {model_name}")
        except Exception as e:
            logger.error(f"❌ Failed to load semantic chunking model: {e}")
            raise
    
    def rechunk_by_file(
        self,
        file_chunks: List[Dict],
        min_tokens: int = 100,
        max_tokens: int = 400,
        similarity_threshold: float = 0.75
    ) -> List[Dict]:
        """
        Re-chunk existing chunks for a single file using semantic grouping
        
        Args:
            file_chunks: List of chunks from same file (sorted by chunk_index)
            min_tokens: Minimum words per semantic chunk
            max_tokens: Maximum words per semantic chunk
            similarity_threshold: Cosine similarity threshold for grouping
            
        Returns:
            List of semantic chunks with metadata
        """
        if not file_chunks:
            return []
        
        # Sort by chunk_index to maintain order
        file_chunks = sorted(file_chunks, key=lambda x: x.get('chunk_index', 0))
        
        # Get file metadata from first chunk
        first_chunk = file_chunks[0]
        course_id = first_chunk.get('course_id')
        file_id = first_chunk.get('file_id')
        
        logger.info(f"🔄 Re-chunking file {file_id}: {len(file_chunks)} chunks → semantic chunking")
        
        # ✅ IMPROVED: Build full text first, then split consistently
        # This ensures sentence splitting is done only once in the same way
        full_text = ' '.join(chunk.get('chunk_text', '') for chunk in file_chunks)
        
        if not full_text or len(full_text.strip()) < 10:
            logger.warning(f"⚠️ File {file_id} has insufficient text, returning original chunks")
            return file_chunks
        
        # Split into sentences (done once on merged text)
        sentences = self._split_arabic_sentences(full_text)
        
        if not sentences:
            logger.warning(f"⚠️ No sentences extracted from file {file_id}")
            return file_chunks  # Return original chunks
        
        logger.debug(f"📝 Extracted {len(sentences)} sentences from file {file_id}")
        
        # ✅ IMPROVED: Build page mapping from original chunks with better tracking
        page_mapping = self._build_page_mapping_from_chunks(file_chunks, sentences)
        
        # Validate with tolerance (2% is acceptable)
        mapping_diff = abs(len(page_mapping) - len(sentences))
        tolerance = max(int(len(sentences) * 0.02), 10)  # 2% or min 10 sentences
        
        if mapping_diff > tolerance:
            logger.warning(
                f"⚠️ Page mapping mismatch for file {file_id}: "
                f"{len(page_mapping)} mappings vs {len(sentences)} sentences "
                f"(diff: {mapping_diff}, tolerance: {tolerance})"
            )
            # Fallback: use first chunk's page for all
            page_mapping = [first_chunk.get('page_number', 0)] * len(sentences)
        else:
            logger.debug(
                f"✅ Page mapping OK for file {file_id}: "
                f"{len(page_mapping)} mappings, {len(sentences)} sentences "
                f"(diff: {mapping_diff} within tolerance)"
            )
        
        # Embed sentences
        try:
            embeddings = self.embedding_model.encode(
                sentences,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True
            )
        except Exception as e:
            logger.error(f"❌ Failed to embed sentences for file {file_id}: {e}")
            return file_chunks  # Return original on error
        
        # Group by semantic similarity
        semantic_chunks = self._group_by_similarity(
            sentences,
            embeddings,
            min_tokens,
            max_tokens,
            similarity_threshold
        )
        
        # ✅ Add metadata with ACCURATE page numbers
        result_chunks = []
        sentence_offset = 0  # Track which sentence we're at
        
        for idx, sem_chunk in enumerate(semantic_chunks):
            sentence_count = sem_chunk['sentence_count']
            
            # Get page number from the FIRST sentence in this semantic chunk
            page_num = page_mapping[sentence_offset] if sentence_offset < len(page_mapping) else first_chunk.get('page_number', 0)
            
            # Determine has_images and image_ids from original chunks
            # Find which original chunk this sentence range came from
            contributing_chunk = self._find_contributing_chunk(file_chunks, sentence_offset)
            has_images = contributing_chunk.get('has_images', False) if contributing_chunk else False
            image_ids = contributing_chunk.get('image_ids', '') if contributing_chunk else ''
            
            result_chunks.append({
                'course_id': course_id,
                'file_id': file_id,
                'chunk_text': sem_chunk['text'],
                'chunk_type': 'pdf_text',
                'chunk_index': idx,
                'page_number': page_num,  # ✅ Accurate page tracking
                'has_images': has_images,
                'image_ids': image_ids,
                # Semantic metadata
                'semantic_metadata': {
                    'sentence_count': sem_chunk['sentence_count'],
                    'word_count': sem_chunk['word_count'],
                    'coherence_score': sem_chunk['coherence_score']
                }
            })
            
            sentence_offset += sentence_count
        
        logger.info(f"✅ Re-chunked file {file_id}: {len(file_chunks)} → {len(result_chunks)} semantic chunks")
        
        return result_chunks
    
    def _build_page_mapping_from_chunks(self, file_chunks: List[Dict], sentences: List[str]) -> List[int]:
        """
        Build page mapping by matching sentences to their original chunks
        
        Args:
            file_chunks: Original chunks with page numbers
            sentences: All sentences extracted from merged text
            
        Returns:
            List mapping sentence index to page number
        """
        page_mapping = []
        sentence_idx = 0
        
        for chunk in file_chunks:
            chunk_text = chunk.get('chunk_text', '').strip()
            chunk_page = chunk.get('page_number', 0)
            
            if not chunk_text:
                continue
            
            # Split this chunk's text into sentences using same method
            chunk_sentences = self._split_arabic_sentences(chunk_text)
            
            # Map these sentences to this chunk's page
            for _ in chunk_sentences:
                if sentence_idx < len(sentences):
                    page_mapping.append(chunk_page)
                    sentence_idx += 1
        
        # If we have remaining sentences (shouldn't happen), use last page
        last_page = file_chunks[-1].get('page_number', 0) if file_chunks else 0
        while sentence_idx < len(sentences):
            page_mapping.append(last_page)
            sentence_idx += 1
        
        return page_mapping
    
    def _find_contributing_chunk(self, file_chunks: List[Dict], sentence_offset: int) -> Optional[Dict]:
        """
        Find which original chunk contributed to a given sentence offset
        
        Args:
            file_chunks: Original chunks
            sentence_offset: Index of sentence in merged text
            
        Returns:
            Contributing chunk dict or None
        """
        cumulative_sentences = 0
        
        for chunk in file_chunks:
            chunk_text = chunk.get('chunk_text', '').strip()
            if not chunk_text:
                continue
            
            chunk_sentences = self._split_arabic_sentences(chunk_text)
            sentence_count = len(chunk_sentences)
            
            if sentence_offset < cumulative_sentences + sentence_count:
                return chunk
            
            cumulative_sentences += sentence_count
        
        # Fallback to last chunk
        return file_chunks[-1] if file_chunks else None
    
    def _split_arabic_sentences(self, text: str) -> List[str]:
        """
        Split text into Arabic-aware sentences with improved filtering
        
        Args:
            text: Input text
            
        Returns:
            List of non-empty sentences
        """
        if not text or not text.strip():
            return []
        
        # Normalize whitespace first
        text = ' '.join(text.split())
        
        # Arabic and English sentence terminators
        terminators = r'[.!?؟!।۔]'
        
        # Split but keep terminators
        parts = re.split(f'({terminators})', text)
        
        # Recombine sentences with their terminators
        sentences = []
        for i in range(0, len(parts) - 1, 2):
            sentence = parts[i].strip()
            terminator = parts[i + 1] if i + 1 < len(parts) else ''
            if sentence:
                combined = (sentence + terminator).strip()
                # Filter: must have at least 3 words AND not be whitespace-only
                if len(combined.split()) >= 3 and combined.strip():
                    sentences.append(combined)
        
        # Handle last part if no terminator
        if len(parts) % 2 == 1 and parts[-1].strip():
            last_sentence = parts[-1].strip()
            if len(last_sentence.split()) >= 3:
                sentences.append(last_sentence)
        
        return sentences
    
    def _group_by_similarity(
        self,
        sentences: List[str],
        embeddings: np.ndarray,
        min_tokens: int,
        max_tokens: int,
        threshold: float
    ) -> List[Dict]:
        """Group sentences by semantic similarity"""
        if not sentences or len(sentences) == 0:
            return []
        
        chunks = []
        
        current_sentences = [sentences[0]]
        current_embedding = embeddings[0]
        current_tokens = len(sentences[0].split())
        
        for i in range(1, len(sentences)):
            sent = sentences[i]
            sent_embedding = embeddings[i]
            sent_tokens = len(sent.split())
            
            # Calculate similarity with current chunk centroid
            similarity = cosine_similarity(
                current_embedding.reshape(1, -1),
                sent_embedding.reshape(1, -1)
            )[0][0]
            
            # Decide: add to current chunk or start new one
            would_exceed = (current_tokens + sent_tokens) > max_tokens
            is_dissimilar = similarity < threshold
            
            if would_exceed or is_dissimilar:
                # Finalize current chunk if it meets minimum
                if current_tokens >= min_tokens:
                    chunks.append({
                        'text': ' '.join(current_sentences),
                        'sentence_count': len(current_sentences),
                        'word_count': current_tokens,
                        'coherence_score': float(similarity)
                    })
                    
                    # Start new chunk
                    current_sentences = [sent]
                    current_embedding = sent_embedding
                    current_tokens = sent_tokens
                else:
                    # Too small, force add
                    current_sentences.append(sent)
                    current_tokens += sent_tokens
                    current_embedding = np.mean([current_embedding, sent_embedding], axis=0)
            else:
                # Add to current chunk
                current_sentences.append(sent)
                current_tokens += sent_tokens
                # Update centroid by averaging embeddings
                current_embedding = np.mean([current_embedding, sent_embedding], axis=0)
        
        # Handle last chunk
        if current_tokens >= min_tokens:
            chunks.append({
                'text': ' '.join(current_sentences),
                'sentence_count': len(current_sentences),
                'word_count': current_tokens,
                'coherence_score': 1.0
            })
        elif chunks:
            # Merge with previous chunk if too small
            chunks[-1]['text'] += ' ' + ' '.join(current_sentences)
            chunks[-1]['sentence_count'] += len(current_sentences)
            chunks[-1]['word_count'] += current_tokens
        
        return chunks


# Global instance
_semantic_chunking_service: Optional[SemanticChunkingService] = None


def get_semantic_chunking_service() -> SemanticChunkingService:
    """Get or create global semantic chunking service instance"""
    global _semantic_chunking_service
    if _semantic_chunking_service is None:
        _semantic_chunking_service = SemanticChunkingService()
    return _semantic_chunking_service
