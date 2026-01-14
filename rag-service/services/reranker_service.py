import httpx
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

# Try to import BGE Reranker
try:
    from FlagEmbedding import FlagReranker
    BGE_AVAILABLE = True
    logger.info("✅ FlagEmbedding BGE Reranker available")
except ImportError:
    BGE_AVAILABLE = False
    logger.warning("⚠️ BGE Reranker (FlagEmbedding) not available")

# Ollama client for reranking
try:
    import ollama
    OLLAMA_AVAILABLE = True
    logger.info("✅ Ollama available for reranking")
except ImportError:
    OLLAMA_AVAILABLE = False
    logger.warning("⚠️ Ollama not available for reranking")

class RerankerService:
    """Advanced reranking with RRF, cross-encoder, and BGE Reranker"""
    
    def __init__(self):
        self.enabled = True  # Enable RRF
        self.k = 60  # RRF constant

        # Initialize rerankers
        self.bge_reranker = None
        self.bge_available = False
        self.ollama_reranker_model = "qllama/bge-reranker-v2-m3"  # User specified model
        self.ollama_available = False

        # Check Ollama BGE reranker FIRST (preferred method)
        if OLLAMA_AVAILABLE:
            try:
                # Test if the model is available
                response = ollama.list()
                model_names = [model.model for model in response.models]
                if any("qllama/bge-reranker-v2-m3" in m for m in model_names):
                    self.ollama_available = True
                    logger.info("✅ Ollama BGE Reranker available (PRIMARY)")
                else:
                    self.ollama_available = False
                    logger.warning("⚠️ Ollama BGE Reranker model not found")
            except Exception as e:
                logger.warning(f"⚠️ Ollama not available: {e}")
                self.ollama_available = False

        # Try FlagEmbedding BGE as fallback
        if BGE_AVAILABLE and not self.ollama_available:
            try:
                logger.info("🔄 Loading BGE Reranker (FlagEmbedding fallback)...")
                # Temporarily disable offline mode for model loading
                import os
                old_offline = os.environ.get('HF_HUB_OFFLINE')
                os.environ['HF_HUB_OFFLINE'] = '0'

                self.bge_reranker = FlagReranker(
                    'BAAI/bge-reranker-v2-m3',
                    use_fp16=True,
                    device="cuda" if self._has_cuda() else "cpu"
                )

                # Restore offline mode
                if old_offline:
                    os.environ['HF_HUB_OFFLINE'] = old_offline
                else:
                    os.environ.pop('HF_HUB_OFFLINE', None)

                self.bge_available = True
                logger.info("✅ BGE Reranker (FlagEmbedding) loaded successfully")
            except Exception as e:
                logger.warning(f"⚠️ BGE Reranker (FlagEmbedding) failed to load: {e}")
                self.bge_available = False
        else:
            self.bge_available = False

        logger.info(f"✅ Reranker initialized (RRF: ✅, BGE: {'✅' if self.bge_available else '❌'}, Ollama: {'✅' if self.ollama_available else '❌'})")
    
    def reciprocal_rank_fusion(self, results_list: List[List[Dict]]) -> List[Dict]:
        """
        Combine multiple search results using RRF
        Score = Σ(1 / (k + rank_i)) for each query
        """
        chunk_scores = {}
        
        for results in results_list:
            for rank, chunk in enumerate(results, start=1):
                chunk_id = chunk["chunk_id"]
                rrf_score = 1.0 / (self.k + rank)
                
                if chunk_id in chunk_scores:
                    chunk_scores[chunk_id]["rrf_score"] += rrf_score
                else:
                    chunk_scores[chunk_id] = {**chunk, "rrf_score": rrf_score, "rank_count": 0}
                
                chunk_scores[chunk_id]["rank_count"] += 1
        
        # Sort by RRF score
        ranked = sorted(chunk_scores.values(), key=lambda x: x["rrf_score"], reverse=True)
        
        logger.info(f"✅ RRF: Combined {len(results_list)} result sets → {len(ranked)} unique chunks")
        return ranked
    
    def rerank(self, query: str, contexts: List[Dict], top_k: int = 5) -> List[Dict]:
        """Enhanced reranking with better signal combination"""
        if not contexts:
            return []
        
        try:
            for ctx in contexts:
                # Enhanced semantic similarity score
                ctx["semantic_score"] = self._semantic_similarity(query, ctx["chunk_text"])
                
                # Text quality signals
                chunk_text = ctx.get("chunk_text", "")
                text_length = len(chunk_text)
                # Prefer chunks between 100-1000 chars (optimal context size)
                if 100 <= text_length <= 1000:
                    length_score = 1.0
                elif text_length < 100:
                    length_score = text_length / 100  # Penalize very short chunks
                else:
                    length_score = max(0.7, 1.0 - (text_length - 1000) / 2000)  # Slight penalty for very long
                
                # File type preference (PDF chunks often more structured)
                file_type_score = 1.0 if ctx.get("chunk_type") == "pdf" else 0.95
                
                # Combine multiple signals with optimized weights
                ctx["final_score"] = (
                    ctx.get("score", 0.5) * 0.35 +           # Original similarity (most important)
                    ctx.get("rrf_score", 0) * 0.25 +          # RRF score (multi-query boost)
                    ctx["semantic_score"] * 0.25 +            # Enhanced semantic similarity
                    length_score * 0.10 +                     # Length quality
                    file_type_score * 0.05                    # File type preference
                )
                
                # Store individual scores for debugging/analytics
                ctx["rerank_signals"] = {
                    "original": ctx.get("score", 0.5),
                    "rrf": ctx.get("rrf_score", 0),
                    "semantic": ctx["semantic_score"],
                    "length": length_score,
                    "file_type": file_type_score
                }
            
            reranked = sorted(contexts, key=lambda x: x["final_score"], reverse=True)
            logger.info(f"✅ Reranked {len(contexts)} → {top_k} with enhanced multi-signal scoring")
            return reranked[:top_k]
        
        except Exception as e:
            logger.error(f"❌ Reranking failed: {e}")
            return contexts[:top_k]
    
    def _semantic_similarity(self, query: str, text: str) -> float:
        """Enhanced semantic similarity with Arabic support and n-gram matching"""
        import re
        
        # Normalize Arabic text (remove diacritics, normalize Alef)
        def normalize_arabic(text: str) -> str:
            text = re.sub(r'[\u064B-\u065F\u0670]', '', text)  # Remove diacritics
            text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
            return text.lower().strip()
        
        query_norm = normalize_arabic(query)
        text_norm = normalize_arabic(text)
        
        # Split into words (Arabic + English)
        query_words = set(re.findall(r'[\w\u0600-\u06FF]+', query_norm))
        text_words = set(re.findall(r'[\w\u0600-\u06FF]+', text_norm))
        
        if not query_words:
            return 0.0
        
        # Word overlap score
        overlap = len(query_words & text_words)
        word_score = overlap / len(query_words) if query_words else 0.0
        
        # Character n-gram overlap (for partial matches and Arabic morphology)
        query_ngrams = set()
        text_ngrams = set()
        for word in query_words:
            if len(word) >= 3:
                query_ngrams.update([word[i:i+3] for i in range(len(word)-2)])
        for word in text_words:
            if len(word) >= 3:
                text_ngrams.update([word[i:i+3] for i in range(len(word)-2)])
        
        ngram_overlap = len(query_ngrams & text_ngrams)
        ngram_score = ngram_overlap / len(query_ngrams) if query_ngrams else 0.0
        
        # Combined score: 70% word match, 30% n-gram match
        return (word_score * 0.7) + (ngram_score * 0.3)

    def _has_cuda(self) -> bool:
        """Check if CUDA is available"""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False

    async def rerank_with_bge(
        self,
        query: str,
        results: List[Dict],
        top_k: int = 10
    ) -> List[Dict]:
        """
        إعادة ترتيب النتائج باستخدام BGE Reranker (Ollama أولاً، ثم FlagEmbedding)

        Args:
            query: السؤال
            results: نتائج البحث الأولية
            top_k: عدد النتائج المطلوبة

        Returns:
            قائمة النتائج المعاد ترتيبها
        """
        # جرب Ollama reranker أولاً (المفضل)
        if self.ollama_available:
            try:
                logger.info("🔄 Using Ollama BGE Reranker (PRIMARY)...")
                return await self.rerank_with_ollama(query, results, top_k)
            except Exception as e:
                logger.warning(f"⚠️ Ollama reranker failed, trying FlagEmbedding: {e}")

        # Fallback للـ FlagEmbedding reranker
        if self.bge_available and self.bge_reranker:
            try:
                logger.info("🔄 Using FlagEmbedding BGE Reranker (FALLBACK)...")
                return await self._rerank_with_flagembedding(query, results, top_k)
            except Exception as e:
                logger.warning(f"⚠️ FlagEmbedding reranker failed: {e}")

        # آخر fallback
        logger.warning("⚠️ No BGE reranker available, using standard reranking")
        return self.rerank(query, results, top_k)

        if not results:
            return []

        try:
            return await self._rerank_with_flagembedding(query, results, top_k)
        except Exception as e:
            logger.error(f"❌ BGE Reranking failed: {e}")
            # Fallback to standard reranking
            return self.rerank(query, results, top_k)

    async def _rerank_with_flagembedding(
        self,
        query: str,
        results: List[Dict],
        top_k: int = 10
    ) -> List[Dict]:
        """
        إعادة ترتيب النتائج باستخدام FlagEmbedding BGE Reranker
        """
        if not self.bge_available or not self.bge_reranker:
            raise Exception("FlagEmbedding BGE Reranker not available")

        # تحضير الأزواج للـ reranker
        pairs = []
        valid_results = []

        for result in results:
            # استخراج النص من النتيجة
            text = self._extract_text_from_result(result)
            if text and len(text.strip()) > 10:
                pairs.append([query, text])
                valid_results.append(result)

        if not pairs:
            raise Exception("No valid text found for FlagEmbedding reranking")

        # حساب الدرجات باستخدام BGE Reranker
        logger.info(f"🔄 FlagEmbedding BGE Reranking {len(pairs)} results...")
        scores = self.bge_reranker.compute_score(pairs)

        # إضافة الدرجات للنتائج
        for i, score in enumerate(scores):
            valid_results[i]['bge_score'] = float(score)
            valid_results[i]['rerank_score'] = float(score)  # للتوافق

        # إعادة الترتيب حسب الدرجة الجديدة
        reranked_results = sorted(
            valid_results,
            key=lambda x: x.get('bge_score', 0),
            reverse=True  # الأعلى أولاً
        )

        logger.info(f"✅ FlagEmbedding BGE Reranking completed, top score: {reranked_results[0].get('bge_score', 'N/A'):.3f}")

        return reranked_results[:top_k]

    def _extract_text_from_result(self, result: Dict) -> Optional[str]:
        """
        استخراج النص من نتيجة البحث

        Args:
            result: نتيجة بحث من Milvus

        Returns:
            النص لإعادة الترتيب
        """
        # محاولة استخراج النص من حقول مختلفة
        text_fields = [
            'chunk_text',
            'text',
            'content',
            'body',
            'description'
        ]

        for field in text_fields:
            if field in result and result[field]:
                text = str(result[field]).strip()
                if text and len(text) > 10:  # تجنب النصوص القصيرة جداً
                    return text

        # إذا لم نجد نص، حاول البحث في metadata
        if 'metadata' in result and isinstance(result['metadata'], dict):
            for field in text_fields:
                if field in result['metadata'] and result['metadata'][field]:
                    text = str(result['metadata'][field]).strip()
                    if text and len(text) > 10:
                        return text

        return None

    def _simple_relevance_score(self, query: str, text: str) -> float:
        """Simple relevance scoring when Ollama fails"""
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())
        overlap = len(query_words & text_words)
        return min(1.0, overlap / len(query_words)) if query_words else 0.5

    async def rerank_with_ollama(
        self,
        query: str,
        results: List[Dict],
        top_k: int = 10
    ) -> List[Dict]:
        """
        إعادة ترتيب النتائج باستخدام Ollama BGE Reranker

        Args:
            query: السؤال
            results: نتائج البحث الأولية
            top_k: عدد النتائج المطلوبة

        Returns:
            قائمة النتائج المعاد ترتيبها
        """
        if not self.ollama_available:
            logger.warning("⚠️ Ollama not available for reranking")
            return self.rerank(query, results, top_k)

        if not results:
            return []

        try:
            # تحضير البيانات للـ reranker
            texts_to_rank = []
            valid_results = []

            for result in results:
                text = self._extract_text_from_result(result)
                if text and len(text.strip()) > 10:
                    # تنسيق النص كما يتوقع Ollama reranker
                    texts_to_rank.append(f"Query: {query}\nDocument: {text}")
                    valid_results.append(result)

            if not texts_to_rank:
                logger.warning("⚠️ No valid text found for Ollama reranking")
                return self.rerank(query, results, top_k)

            logger.info(f"🔄 Ollama reranking {len(texts_to_rank)} results...")

            # استخدام Ollama generate مع task classification أو ranking
            # BGE reranker models في Ollama يمكن استخدامها مع generate
            scores = []
            for text_input in texts_to_rank:
                try:
                    response = ollama.generate(
                        model=self.ollama_reranker_model,
                        prompt=f"Rate the relevance of this document to the query on a scale of 0-1:\n\n{text_input}\n\nRelevance score:",
                        options={
                            "temperature": 0.0,  # Deterministic
                            "num_predict": 10    # Short response
                        }
                    )

                    # استخراج الدرجة من الرد
                    score_text = response['response'].strip()

                    # فحص إذا كان الرد صحيحاً
                    if len(score_text) == 0 or score_text.count('!') > 5 or score_text.count('?') > 5 or len(score_text) > 100:
                        # الرد غير صحيح - استخدم تقييم بسيط
                        logger.warning(f"⚠️ Ollama reranker returned invalid response, using fallback scoring")
                        score = self._simple_relevance_score(query, text_input.split("Document: ")[-1])
                    else:
                        try:
                            # محاولة استخراج رقم أولاً
                            import re
                            numbers = re.findall(r'[0-9]*\.?[0-9]+', score_text)
                            if numbers:
                                score = float(numbers[0])
                                score = max(0.0, min(1.0, score))
                            else:
                                # محاولة البحث عن كلمات مفتاحية
                                score_text_lower = score_text.lower()
                                if any(word in score_text_lower for word in ['high', 'relevant', 'yes', 'نعم']):
                                    score = 0.8
                                elif any(word in score_text_lower for word in ['low', 'not', 'no', 'irrelevant', 'لا']):
                                    score = 0.2
                                else:
                                    score = 0.5  # Default
                        except:
                            score = 0.5  # Default if parsing fails

                    scores.append(score)

                except Exception as e:
                    logger.warning(f"⚠️ Ollama reranking failed for one item: {e}")
                    scores.append(0.5)  # Default score

            # إضافة الدرجات للنتائج
            for i, score in enumerate(scores):
                valid_results[i]['ollama_score'] = float(score)
                valid_results[i]['rerank_score'] = float(score)

            # إعادة الترتيب حسب الدرجة
            reranked_results = sorted(
                valid_results,
                key=lambda x: x.get('ollama_score', 0),
                reverse=True  # الأعلى أولاً
            )

            logger.info(f"✅ Ollama reranking completed, top score: {reranked_results[0].get('ollama_score', 'N/A'):.3f}")

            return reranked_results[:top_k]

        except Exception as e:
            logger.error(f"❌ Ollama reranking failed: {e}")
            # Fallback to standard reranking
            return self.rerank(query, results, top_k)
