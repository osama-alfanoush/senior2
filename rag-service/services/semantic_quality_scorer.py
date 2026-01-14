"""
Semantic Quality Scorer
Uses semantic chunk metadata (coherence_score, sentence_count) for better ranking
"""

import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


class SemanticQualityScorer:
    """Score chunks based on semantic quality metadata from semantic chunking"""
    
    def score_with_semantic_quality(self, chunks: List[Dict]) -> List[Dict]:
        """
        Boost scores for semantically coherent chunks
        
        Factors:
        - Coherence score (from semantic chunking)
        - Sentence count (complete thoughts)
        - Word count (sufficient detail)
        
        Args:
            chunks: List of chunks with scores
        
        Returns:
            Re-scored chunks sorted by new score
        """
        if not chunks:
            return chunks
        
        boosted_count = 0
        total_boost = 0.0
        
        for chunk in chunks:
            base_score = chunk.get('score', 0.5)
            
            # Extract semantic metadata (if available)
            semantic_meta = chunk.get('semantic_metadata', {})
            
            if semantic_meta:
                coherence = semantic_meta.get('coherence_score', 0.5)
                sentence_count = semantic_meta.get('sentence_count', 1)
                word_count = semantic_meta.get('word_count', 50)
                
                # Quality boost factors
                coherence_boost = coherence * 0.1  # Up to +10%
                completeness_boost = min(sentence_count / 5.0, 1.0) * 0.05  # Up to +5%
                detail_boost = min(word_count / 200.0, 1.0) * 0.05  # Up to +5%
                
                # Apply boost
                quality_boost = coherence_boost + completeness_boost + detail_boost
                new_score = base_score * (1.0 + quality_boost)
                
                chunk['score'] = new_score
                chunk['semantic_quality_boost'] = quality_boost
                chunk['original_score'] = base_score
                
                boosted_count += 1
                total_boost += quality_boost
                
                logger.debug(
                    f"📊 Chunk {chunk.get('chunk_id')}: "
                    f"base={base_score:.3f}, boosted={new_score:.3f} (+{quality_boost:.2%})"
                )
        
        if boosted_count > 0:
            avg_boost = total_boost / boosted_count
            logger.info(
                f"📊 Semantic quality scoring: Boosted {boosted_count}/{len(chunks)} chunks "
                f"(avg boost: +{avg_boost:.2%})"
            )
        
        # Sort by new score
        return sorted(chunks, key=lambda x: x.get('score', 0), reverse=True)

