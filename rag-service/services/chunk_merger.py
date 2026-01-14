from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class ChunkMerger:
    """Merge small adjacent chunks for better context"""
    
    def __init__(self, min_chunk_size: int = 100):
        self.min_chunk_size = min_chunk_size
    
    def merge_small_chunks(self, contexts: List[Dict]) -> List[Dict]:
        """Merge consecutive small chunks from same file with index validation"""
        if not contexts:
            return contexts
        
        # Sort by file_id and chunk_id to ensure correct order
        sorted_contexts = sorted(
            contexts, 
            key=lambda x: (x.get("file_id", 0), x.get("chunk_id", 0))
        )
        
        merged = []
        current_group = []
        current_file_id = None
        
        for ctx in sorted_contexts:
            file_id = ctx.get("file_id")
            chunk_text = ctx.get("chunk_text", "")
            chunk_id = ctx.get("chunk_id", 0)
            
            # Calculate current group size
            current_size = sum(len(c.get("chunk_text", "")) for c in current_group)
            
            # Check if we can merge with current group
            can_merge = (
                file_id == current_file_id and
                current_group and
                chunk_id == current_group[-1].get("chunk_id", 0) + 1 and  # Adjacent chunks only
                current_size + len(chunk_text) <= 1000  # Max merged chunk size
            )
            
            if can_merge:
                current_group.append(ctx)
            else:
                # Save current group and start new one
                if current_group:
                    merged.append(self._merge_group(current_group))
                current_group = [ctx]
                current_file_id = file_id
        
        # Add last group
        if current_group:
            merged.append(self._merge_group(current_group))
        
        logger.info(f"✅ Merged {len(contexts)} chunks → {len(merged)} merged chunks")
        return merged
    
    def _merge_group(self, group: List[Dict]) -> Dict:
        """Merge a group of chunks"""
        if len(group) == 1:
            return group[0]
        
        merged_text = " ".join([c["chunk_text"] for c in group])
        avg_score = sum([c.get("score", 0) for c in group]) / len(group)
        
        return {
            "chunk_text": merged_text,
            "score": round(avg_score, 4),
            "file_id": group[0]["file_id"],
            "chunk_type": group[0]["chunk_type"],
            "chunk_id": group[0]["chunk_id"],
            "distance": group[0].get("distance", 0),
            "merged_from": len(group)
        }
