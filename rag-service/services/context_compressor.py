from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class ContextCompressor:
    """Compress and optimize context for LLM"""
    
    def __init__(self, max_tokens: int = 4000):
        self.max_tokens = max_tokens
    
    def compress_contexts(
        self, 
        query: str, 
        contexts: List[Dict], 
        max_length: int = 8000
    ) -> List[Dict]:
        """
        Extract most relevant sentences from each chunk
        Reduce context size while keeping relevance
        
        Args:
            query: Search query
            contexts: List of document contexts
            max_length: Maximum total character length
        
        Returns:
            Compressed contexts list
        """
        compressed = []
        total_length = 0
        
        for ctx in contexts:
            text = ctx.get("chunk_text", "")
            if not text:
                continue
            
            sentences = self._split_sentences(text)
            
            # Score and rank sentences by relevance to query
            scored_sentences = [
                (sent, self._sentence_relevance(sent, query))
                for sent in sentences
            ]
            scored_sentences.sort(key=lambda x: x[1], reverse=True)
            
            # Take top sentences up to length limit
            compressed_text = ""
            for sent, score in scored_sentences:
                sent_length = len(sent)
                if total_length + sent_length > max_length:
                    break
                compressed_text += sent + " "
                total_length += sent_length
            
            if compressed_text:
                compressed_ctx = ctx.copy()
                compressed_ctx["chunk_text"] = compressed_text.strip()
                compressed_ctx["compressed"] = True
                compressed.append(compressed_ctx)
        
        logger.info(f"✅ Compressed {len(contexts)} chunks → {len(compressed)} chunks ({total_length} chars)")
        return compressed
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        import re
        sentences = re.split(r'[.!?؟]+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]
    
    def _sentence_relevance(self, sentence: str, query: str) -> float:
        """Score sentence relevance to query (with Arabic support)"""
        import re
        
        # Normalize Arabic
        def normalize_arabic(text: str) -> str:
            text = re.sub(r'[\u064B-\u065F\u0670]', '', text)  # Remove diacritics
            text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
            return text.lower().strip()
        
        q_norm = normalize_arabic(query)
        s_norm = normalize_arabic(sentence)
        
        # Extract words (Arabic + English)
        query_words = set(re.findall(r'[\w\u0600-\u06FF]{2,}', q_norm))
        sent_words = set(re.findall(r'[\w\u0600-\u06FF]{2,}', s_norm))
        
        if not query_words:
            return 0.0
        
        # Word overlap
        overlap = len(query_words & sent_words)
        word_score = overlap / len(query_words) if query_words else 0.0
        
        # Character n-gram overlap for partial matches
        query_ngrams = set()
        sent_ngrams = set()
        for word in query_words:
            if len(word) >= 3:
                query_ngrams.update([word[i:i+3] for i in range(len(word)-2)])
        for word in sent_words:
            if len(word) >= 3:
                sent_ngrams.update([word[i:i+3] for i in range(len(word)-2)])
        
        ngram_overlap = len(query_ngrams & sent_ngrams)
        ngram_score = ngram_overlap / len(query_ngrams) if query_ngrams else 0.0
        
        return (word_score * 0.7) + (ngram_score * 0.3)
