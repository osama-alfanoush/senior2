from typing import Dict, List, Optional
import logging
import sys
from sqlalchemy.orm import Session
from services.image_linking_service import ImageLinkingService
from .embedding_service import EmbeddingService
from .milvus_service import MilvusService
from .llm_service import LLMService
from .reranker_service import RerankerService
from .chunk_merger import ChunkMerger
from .query_rewriter import QueryRewriter
from .query_expansion import QueryExpansionService
from .crag_service import CRAGService
from .chain_of_verification import ChainOfVerification
from .self_rag import SelfRAG
from .chat_history_service import ChatHistoryService
from .unified_search_service import UnifiedSearchService
from .comparison_query_handler import ComparisonQueryHandler
from .conflict_resolution import conflict_resolver
from .observability import ObservabilityMixin, performance_metrics
from config import settings
import time
import os
os.environ["HF_HUB_OFFLINE"] = "0"
logger = logging.getLogger(__name__)
# Force INFO level for diagnostic logging
logger.setLevel(logging.INFO)
# Ensure handler exists and is set to INFO
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(levelname)s:%(name)s:%(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)


class RAGService(ObservabilityMixin):
    """Production RAG with advanced optimization and conversation memory"""
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.milvus_service = MilvusService()
        self.llm_service = LLMService()
        self.reranker_service = RerankerService()  # Enhanced reranker with RRF and BGE
        self.chunk_merger = ChunkMerger()
        self.query_rewriter = QueryRewriter()
        self.query_expansion = QueryExpansionService()
        self.crag = CRAGService()
        self.cove = ChainOfVerification()
        self.self_rag = SelfRAG()
        self.chat_history_service = ChatHistoryService(memory_size=5)
        self.unified_search = UnifiedSearchService()  # Multi-modal search
        # Comparison query handler (domain-agnostic, works for any content type)
        self.comparison_handler = ComparisonQueryHandler(domain='general')  # Can be 'medical', 'technical', etc.
        
        # ✨ NEW: Enhanced retrieval services
        from services.spatial_retrieval_service import SpatialRetrievalService
        from services.semantic_quality_scorer import SemanticQualityScorer
        from services.arabic_query_processor import ArabicQueryProcessor
        
        self.spatial_retrieval = SpatialRetrievalService(self.milvus_service)
        self.semantic_quality_scorer = SemanticQualityScorer()
        self.arabic_processor = ArabicQueryProcessor()
        
        # Balanced guardrail thresholds (prevents over-refusal while maintaining safety)
        self.CONFIDENCE_HIGH = 0.7   # High confidence: always answer normally
        self.CONFIDENCE_MEDIUM = 0.4  # Medium confidence: answer with caution
        self.CONFIDENCE_LOW = 0.3     # Low confidence: only refuse if ALL signals weak
        
        logger.info("✅ Advanced RAG Service with Memory, Query Expansion, CRAG, BGE Reranker, CoVe, Unified Search, Comparison Handler, Spatial Retrieval, Semantic Quality Scoring, Arabic Processing, and Balanced Guardrails initialized")
    
    async def query(
        self, 
        question: str, 
        course_id: int, 
        top_k: int = None,
        use_hybrid: bool = True,
        merge_chunks: bool = True,
        rewrite_strategy: str = None,  # hyde, step_back, multi_query, decompose
        use_query_expansion: bool = None,  # None = auto-detect, True/False = override
        use_self_reflection: bool = True,
        # Memory/Conversation parameters
        db: Session = None,
        user_id: int = None,
        conversation_id: int = None,
        use_memory: bool = True,
        generate_suggestions: bool = False,
        # File filtering
        file_id: Optional[int] = None,
        # Multi-modal search
        use_unified_search: bool = True,  # Use unified search (text + images)
        include_images: bool = None,  # None = auto-detect, True/False = override
        # Performance monitoring and A/B testing
        use_semantic_quality: bool = True,  # Enable semantic quality scoring
        use_spatial: bool = True,  # Enable spatial enrichment
        track_performance: bool = True  # Track performance metrics
    ) -> Dict:
        """
        Advanced RAG pipeline with conversation memory:
        1. Load conversation memory (last 5 messages)
        2. Query rewriting (HyDE, Step-back, Multi-query, Decompose)
        3. Multi-query embedding & search
        4. RRF fusion
        5. Reranking
        6. Chunk merging
        7. Answer generation with memory context
        8. Self-reflection & correction
        9. Store conversation in database
        10. Generate follow-up suggestions
        """
        start_time = time.time()
        
        # Initialize performance metrics
        performance_metrics = {
            'arabic_time': 0.0,
            'search_time': 0.0,
            'rerank_time': 0.0,
            'semantic_time': 0.0,
            'spatial_time': 0.0,
            'total_time': 0.0
        }
        
        if top_k is None:
            top_k = settings.top_k
        
        try:
            logger.info("=" * 80)
            logger.info(f"🚀 STARTING RAG QUERY")
            logger.info(f"📝 Question: {question[:100]}...")
            logger.info(f"📚 Course ID: {course_id}, File ID: {file_id}, Top K: {top_k}")
            logger.info(f"⚙️  Config: hybrid={use_hybrid}, unified_search={use_unified_search}, include_images={include_images}")
            logger.info(f"⚙️  Enhancements: semantic_quality={use_semantic_quality}, spatial={use_spatial}")
            logger.info("=" * 80)
            
            # Step 0: Handle conversation and memory
            conversation_memory = None
            actual_conversation_id = None
            
            logger.info("📋 Step 0: Loading conversation memory...")
            if db and user_id and use_memory:
                # Get or create conversation
                conversation = self.chat_history_service.get_or_create_conversation(
                    db, user_id, course_id, conversation_id
                )
                actual_conversation_id = conversation.id
                logger.info(f"   ✅ Conversation ID: {actual_conversation_id}")
                
                # Add user message to history
                self.chat_history_service.add_user_message(db, actual_conversation_id, question)
                logger.info(f"   ✅ Added user message to conversation")
                
                # Get formatted memory for prompt
                conversation_memory = self.chat_history_service.format_memory_for_prompt(
                    db, actual_conversation_id
                )
                
                if conversation_memory:
                    logger.info(f"   ✅ Loaded conversation memory ({len(conversation_memory)} chars)")
                else:
                    logger.info(f"   ℹ️  No previous conversation history")
            else:
                logger.info(f"   ⏭️  Skipping memory (db={db is not None}, user_id={user_id}, use_memory={use_memory})")

            # ✨ Step 0.5: Arabic Query Processing (NEW)
            logger.info("")
            logger.info("📋 Step 0.5: Arabic query processing...")
            arabic_start = time.time()
            arabic_processed = self.arabic_processor.process_arabic_query(question)
            
            if arabic_processed['is_arabic']:
                search_query = self.arabic_processor.get_search_query(arabic_processed)
                logger.info(f"   ✅ Arabic query enhanced:")
                logger.info(f"      Original: {arabic_processed['original'][:50]}...")
                logger.info(f"      Enhanced: {search_query[:50]}...")
                logger.info(f"      Keywords: {arabic_processed['keywords'][:50]}...")
            else:
                search_query = question
                logger.info(f"   ℹ️  Non-Arabic query, using as-is")
            
            performance_metrics['arabic_time'] = (time.time() - arabic_start) * 1000

            # Define file_id_for_search for use throughout the function
            file_id_for_search = str(file_id) if file_id else None
            if file_id_for_search:
                logger.info(f"   📁 Filtering by file_id: {file_id_for_search}")

            # Step 1: Smart query processing - detect complexity and choose strategy
            logger.info("")
            logger.info("📋 Step 1: Query processing and expansion...")
            # Use processed query (Arabic-enhanced if applicable)
            queries = [search_query]
            
            # Check if comparison question (domain-agnostic detection)
            is_comparison = self.comparison_handler.is_comparison_question(question)
            if is_comparison:
                logger.info(f"   🔍 Comparison question detected")
            
            # Auto-detect query complexity
            query_complexity = self._detect_query_complexity(question)
            logger.info(f"   🔍 Query complexity detected: {query_complexity}")
            
            # If comparison question detected, generate optimized queries (unless rewrite_strategy is set)
            if is_comparison and not rewrite_strategy:
                logger.info(f"   🔄 Generating comparison-optimized queries...")
                queries = self.comparison_handler.generate_comparison_queries(question, max_queries=5)
                logger.info(f"   ✅ Generated {len(queries)} comparison queries")
                for i, q in enumerate(queries, 1):
                    logger.info(f"      {i}. {q[:60]}...")
            
            # If rewrite_strategy is explicitly requested, use it (mutually exclusive with comparison handler)
            # ✅ IMPROVED: Enable focused decomposition for comparison questions
            elif rewrite_strategy:
                if rewrite_strategy.lower() == "decompose":
                    # ✅ For comparison questions, use focused decomposition
                    if is_comparison:
                        logger.info(f"   🔍 Comparison question detected - using focused decomposition")
                        entities = self._extract_comparison_entities(question)
                        if len(entities) == 2:
                            # Create focused sub-queries for each entity
                            queries = [
                                f"{entities[0]} morphology characteristics features",
                                f"{entities[1]} morphology characteristics features",
                                search_query  # Original for context (Arabic-enhanced if applicable)
                            ]
                            logger.info(f"   ✅ Created {len(queries)} focused sub-queries for comparison")
                            for i, q in enumerate(queries, 1):
                                logger.info(f"      {i}. {q[:60]}...")
                        else:
                            # Fallback to standard decomposition
                            logger.info(f"   🔄 Using standard decomposition...")
                            rewrite_result = self.query_rewriter.rewrite_query(question, rewrite_strategy)
                            queries = rewrite_result["rewritten"]
                            logger.info(f"   ✅ Rewrote query: {len(queries)} query variations")
                            for i, q in enumerate(queries, 1):
                                logger.info(f"      {i}. {q[:60]}...")
                    else:
                        # For non-comparison questions, disable decompose (too many queries)
                        logger.warning(f"   ⚠️ Query decomposition DISABLED for non-comparison questions - creates too many queries")
                        logger.warning(f"   💡 Using original query instead. For better results, use 'hyde', 'step_back', or 'multi_query'")
                        queries = [question]  # Use original query only
                else:
                    logger.info(f"   🔄 Using rewrite strategy: {rewrite_strategy}")
                    rewrite_result = self.query_rewriter.rewrite_query(question, rewrite_strategy)
                    queries = rewrite_result["rewritten"]
                    logger.info(f"   ✅ Rewrote query: {len(queries)} query variations")
                    for i, q in enumerate(queries, 1):
                        logger.info(f"      {i}. {q[:60]}...")
            
            # Otherwise, use expansion for medium/complex queries (if enabled)
            elif use_query_expansion is not False:  # None or True
                if query_complexity == 'simple':
                    # Simple queries don't need expansion
                    queries = [question]
                    logger.info(f"   ⏭️  Simple query detected, skipping expansion")
                elif query_complexity in ['medium', 'complex']:
                    # Use expansion for medium/complex queries
                    logger.info(f"   🔄 Expanding {query_complexity} query...")
                    expanded_queries = self.query_expansion.expand_query(question, max_expansions=3)
                    queries = expanded_queries
                    logger.info(f"   ✅ Query expansion: {len(queries)} query variations")
                    for i, q in enumerate(queries, 1):
                        logger.info(f"      {i}. {q[:60]}...")
                else:
                    # Default: use expansion if explicitly enabled
                    if use_query_expansion:
                        logger.info(f"   🔄 Expanding query (explicitly enabled)...")
                        expanded_queries = self.query_expansion.expand_query(question, max_expansions=3)
                        queries = expanded_queries
                        logger.info(f"   ✅ Query expansion: {len(queries)} query variations")
                    else:
                        logger.info(f"   ⏭️  Query expansion disabled")
            
            # Step 2: Multi-query search & retrieval
            logger.info("")
            logger.info("📋 Step 2: Multi-query search & retrieval...")
            search_start = time.time()
            
            # ✅ NEW: Detect anatomical location from question for filtering
            anatomical_filter = self._detect_anatomical_location(search_query)
            if anatomical_filter:
                logger.info(f"   🦷 Detected anatomical location filter: {anatomical_filter}")
            
            # ✅ NEW: Extract important terms for boosting
            important_terms = self._extract_important_terms(search_query)
            if important_terms:
                logger.info(f"   ⚡ Important terms for boosting: {', '.join(important_terms[:5])}")
            
            # Use unified search if enabled, otherwise fallback to text-only
            if use_unified_search:
                logger.info(f"   🔍 Using unified multi-modal search (text + images)")
                # Use unified multi-modal search (text + images)
                all_search_results = []
                # Use top_k for search
                search_top_k = top_k
                for idx, q in enumerate(queries, 1):
                    logger.info(f"   🔍 Searching query {idx}/{len(queries)}: {q[:50]}...")
                    search_config = {
                        'include_text': True,
                        'include_full_pages': include_images if include_images is not None else True,
                        'include_figures': include_images if include_images is not None else True,
                        'text_top_k': search_top_k * 2,  # Retrieve more for better coverage
                        'image_top_k': 10,
                        'relevance_threshold': 0.5,
                        'anatomical_filter': anatomical_filter,  # ✅ Pass anatomical filter
                        'important_terms': important_terms  # ✅ Pass important terms
                    }
                    logger.info(f"      Config: text={search_config['include_text']}, pages={search_config['include_full_pages']}, figures={search_config['include_figures']}")
                    
                    try:
                        search_result = await self.unified_search.search_all(
                            query=q,
                            course_id=str(course_id),
                            search_config=search_config
                        )
                        text_count = len(search_result.get('text_results', []))
                        page_count = len(search_result.get('full_page_results', []))
                        figure_count = len(search_result.get('figure_results', []))
                        logger.info(f"      ✅ Found: {text_count} text, {page_count} pages, {figure_count} figures")
                        all_search_results.append(search_result)
                    except Exception as e:
                        logger.warning(f"      ⚠️ Unified search failed: {e}, falling back to text-only")
                        # Fallback to text-only search
                        logger.info(f"      🔄 Generating embedding for fallback search...")
                        query_embedding = self.embedding_service.embed_query(q)
                        if use_hybrid:
                            logger.info(f"      🔍 Hybrid search (text + keyword)...")
                            fallback_results = self.milvus_service.hybrid_search(
                                query_embedding, q, str(course_id), top_k=20, file_id=file_id_for_search
                            )
                        else:
                            logger.info(f"      🔍 Semantic search only...")
                            fallback_results = self.milvus_service.search(
                                query_embedding, str(course_id), top_k=20, file_id=file_id_for_search
                            )
                        logger.info(f"      ✅ Fallback found: {len(fallback_results)} results")
                        all_search_results.append({
                            'text_results': fallback_results,
                            'full_page_results': [],
                            'figure_results': [],
                            'combined_results': fallback_results
                        })
                
                # Merge results from multiple queries
                if len(all_search_results) > 1:
                    logger.info(f"   🔗 Merging {len(all_search_results)} result sets using RRF...")
                    # Combine text results
                    all_text_results = []
                    all_page_results = []
                    all_figure_results = []
                    
                    for sr in all_search_results:
                        all_text_results.append(sr['text_results'])
                        all_page_results.append(sr['full_page_results'])
                        all_figure_results.append(sr['figure_results'])
                    
                    # RRF fusion for each type
                    if all_text_results:
                        logger.info(f"      🔄 Applying RRF to {len(all_text_results)} text result sets...")
                        merged_text = self.reranker_service.reciprocal_rank_fusion(all_text_results)
                        logger.info(f"      ✅ Merged text results: {len(merged_text)} chunks")
                    else:
                        merged_text = []
                    
                    # Combine image results (simple merge for now)
                    merged_pages = []
                    merged_figures = []
                    seen_ids = set()
                    
                    for page_results in all_page_results:
                        for pr in page_results:
                            key = (pr.get('file_id'), pr.get('page_number'), pr.get('chunk_id'))
                            if key not in seen_ids:
                                merged_pages.append(pr)
                                seen_ids.add(key)
                    
                    seen_ids.clear()
                    for fig_results in all_figure_results:
                        for fr in fig_results:
                            key = (fr.get('file_id'), fr.get('page_number'), fr.get('chunk_id'))
                            if key not in seen_ids:
                                merged_figures.append(fr)
                                seen_ids.add(key)
                    
                    # Use combined results from unified search
                    contexts = merged_text + merged_pages + merged_figures
                    logger.info(f"   ✅ Unified search merged: {len(merged_text)} text + {len(merged_pages)} pages + {len(merged_figures)} figures = {len(contexts)} total")
                else:
                    # Single query result
                    sr = all_search_results[0]
                    contexts = sr['combined_results']
                    logger.info(f"   ✅ Single query result: {len(sr['text_results'])} text + {len(sr['full_page_results'])} pages + {len(sr['figure_results'])} figures = {len(contexts)} total")
            else:
                # Legacy text-only search
                logger.info(f"   🔍 Using legacy text-only search")
                all_results = []
                file_id_for_search = str(file_id) if file_id else None
                for idx, q in enumerate(queries, 1):
                    logger.info(f"   🔍 Searching query {idx}/{len(queries)}: {q[:50]}...")
                    logger.info(f"      🔄 Generating embedding...")
                    query_embedding = self.embedding_service.embed_query(q)
                    
                    if use_hybrid:
                        logger.info(f"      🔍 Hybrid search (text + keyword)...")
                        results = self.milvus_service.hybrid_search(
                            query_embedding, q, str(course_id), top_k=20, file_id=file_id_for_search
                        )
                    else:
                        logger.info(f"      🔍 Semantic search only...")
                        results = self.milvus_service.search(
                            query_embedding, str(course_id), top_k=20, file_id=file_id_for_search
                        )
                    
                    logger.info(f"      ✅ Found: {len(results)} results")
                    all_results.append(results)
                
                # Step 3: RRF Fusion if multiple queries
                if len(all_results) > 1:
                    logger.info(f"   🔗 Applying RRF fusion to {len(all_results)} result sets...")
                    contexts = self.reranker_service.reciprocal_rank_fusion(all_results)
                    logger.info(f"   ✅ RRF fusion: {len(contexts)} combined results")
                else:
                    contexts = all_results[0] if all_results else []
                    logger.info(f"   ✅ Single query result: {len(contexts)} results")
            
            performance_metrics['search_time'] = (time.time() - search_start) * 1000
            
            logger.info("")
            logger.info(f"📋 Step 3: Initial retrieval complete - {len(contexts)} contexts retrieved")
            if contexts:
                top_scores = [ctx.get('score', ctx.get('final_score', 0)) for ctx in contexts[:5]]
                logger.info(f"   📊 Top 5 scores: {[f'{s:.2f}' for s in top_scores]}")
                
                # DIAGNOSTIC: Show top 3 retrieved chunks (BOTH logger and print)
                logger.info("   📄 TOP 3 RETRIEVED CHUNKS (DIAGNOSTIC):")
                print("\n" + "="*80)
                print("🔍 DIAGNOSTIC: TOP 3 RETRIEVED CHUNKS (AFTER INITIAL RETRIEVAL)")
                print("="*80)
                for i, ctx in enumerate(contexts[:3], 1):
                    chunk_text = ctx.get('chunk_text', '')[:200]
                    score = ctx.get('score', ctx.get('final_score', 0))
                    chunk_type = ctx.get('type', 'unknown')
                    file_id = ctx.get('file_id', 'N/A')
                    chunk_id = ctx.get('chunk_id', 'N/A')
                    logger.info(f"      {i}. Score={score:.3f}, Type={chunk_type}, File={file_id}")
                    logger.info(f"         Text: {chunk_text[:150]}...")
                    print(f"{i}. Score={score:.3f}, Type={chunk_type}, File={file_id}, ChunkID={chunk_id}")
                    print(f"   Text: {chunk_text}")
                    print()
                print("="*80 + "\n")
            
            # ✨ EARLY EXIT 1: No contexts retrieved
            if not contexts:
                logger.warning("   ⚠️ No contexts retrieved - returning no results response")
                return self._no_results_response(question, course_id, start_time, actual_conversation_id)
            
            # ✨ EARLY EXIT 2: All contexts have very low scores
            if contexts and all(ctx.get('score', ctx.get('final_score', 0)) < 0.3 for ctx in contexts):
                logger.warning("   ⚠️ All retrieved contexts have very low scores (<0.3) - returning low confidence response")
                return self._low_confidence_response(question, course_id, start_time, actual_conversation_id, contexts)
            
            # Step 3.5: CRAG - Evaluate retrieval quality
            logger.info("")
            logger.info("📋 Step 3.5: CRAG - Evaluating retrieval quality...")
            # ✅ Use stricter threshold for comparison questions
            crag_evaluation = self.crag.evaluate_retrieval_quality(
                question, contexts, top_k=top_k, is_comparison=is_comparison
            )
            logger.info(f"   📊 CRAG quality score: {crag_evaluation.get('quality_score', 0):.3f}")
            
            # ✨ EARLY EXIT 3: Excellent retrieval quality - skip corrective search
            skip_corrective_search = False
            if crag_evaluation.get('quality_score', 0) > 0.85 and len(contexts) >= top_k:
                logger.info("   ✅ Excellent retrieval quality - skipping corrective search")
                skip_corrective_search = True
            
            # Step 3.6: Corrective search if quality is low
            # ✅ Use stricter threshold for comparison questions
            if not skip_corrective_search and self.crag.should_perform_corrective_search(crag_evaluation, is_comparison=is_comparison):
                logger.warning(f"   ⚠️ Low retrieval quality ({crag_evaluation['quality_score']:.3f}) - performing corrective search")
                corrective_query = self.crag.generate_corrective_query(question, crag_evaluation)
                logger.info(f"   🔄 Corrective query: {corrective_query[:60]}...")
                
                # Perform corrective search with improved query
                logger.info(f"   🔄 Generating embedding for corrective search...")
                corrective_embedding = self.embedding_service.embed_query(corrective_query)
                
                if use_hybrid:
                    logger.info(f"   🔍 Corrective hybrid search...")
                    corrective_results = self.milvus_service.hybrid_search(
                        corrective_embedding, corrective_query, str(course_id), 
                        top_k=top_k * 2, file_id=file_id_for_search
                    )
                else:
                    logger.info(f"   🔍 Corrective semantic search...")
                    corrective_results = self.milvus_service.search(
                        corrective_embedding, str(course_id), 
                        top_k=top_k * 2, file_id=file_id_for_search
                    )
                
                logger.info(f"   ✅ Corrective search found: {len(corrective_results)} results")
                
                # Merge with original results (corrective results get higher priority)
                if corrective_results:
                    # Combine and deduplicate
                    existing_ids = {ctx.get("chunk_id") for ctx in contexts}
                    added_count = 0
                    for corr_result in corrective_results:
                        if corr_result.get("chunk_id") not in existing_ids:
                            contexts.append(corr_result)
                            existing_ids.add(corr_result.get("chunk_id"))
                            added_count += 1
                    
                    logger.info(f"   ✅ CRAG: Added {added_count} new corrective results (total: {len(contexts)})")
                else:
                    logger.info(f"   ℹ️  No new corrective results to add")
            else:
                logger.info(f"   ✅ CRAG quality acceptable, skipping corrective search")
            
            # Step 4: Reranking with BGE cross-encoder (more accurate than semantic similarity)
            logger.info("")
            logger.info("📋 Step 4: Reranking contexts...")
            rerank_start = time.time()
            
            # DIAGNOSTIC: Show contexts before reranking
            logger.info(f"   📊 Contexts BEFORE reranking: {len(contexts)}")
            if contexts:
                pre_rerank_scores = [ctx.get('score', ctx.get('final_score', 0)) for ctx in contexts[:5]]
                logger.info(f"      Top 5 scores: {[f'{s:.3f}' for s in pre_rerank_scores]}")
            
            # Use BGE reranker if available, otherwise fall back to semantic reranking
            # INCREASED: Keep more chunks after reranking (top_k * 3 instead of * 2) so compression doesn't delete them
            if (hasattr(self.reranker_service, 'bge_reranker') and
                self.reranker_service.bge_reranker is not None and
                hasattr(self.reranker_service.bge_reranker, 'use_cross_encoder') and
                self.reranker_service.bge_reranker.use_cross_encoder):
                logger.info("   🎯 Using BGE cross-encoder reranker")
                logger.info(f"   🔄 Reranking {len(contexts)} contexts...")
                # Keep more chunks (top_k * 3) to preserve good results
                contexts = await self.reranker_service.rerank_with_bge(question, contexts, top_k=top_k * 3)
                logger.info(f"   ✅ BGE reranking complete: {len(contexts)} contexts (kept top_k * 3 for better preservation)")
            else:
                logger.info("   🎯 Using semantic reranker (BGE reranker not available)")
                logger.info(f"   🔄 Reranking {len(contexts)} contexts...")
                # Keep more chunks (top_k * 3) to preserve good results
                contexts = self.reranker_service.rerank(question, contexts, top_k=top_k * 3)
                logger.info(f"   ✅ Semantic reranking complete: {len(contexts)} contexts (kept top_k * 3 for better preservation)")
            
            # DIAGNOSTIC: Show contexts after reranking (BOTH logger and print)
            if contexts:
                post_rerank_scores = [ctx.get('score', ctx.get('final_score', 0)) for ctx in contexts[:5]]
                logger.info(f"   📊 Contexts AFTER reranking: {len(contexts)}")
                logger.info(f"      Top 5 scores: {[f'{s:.3f}' for s in post_rerank_scores]}")
                logger.info(f"   📄 TOP 3 AFTER RERANKING:")
                print("\n" + "="*80)
                print("🔍 DIAGNOSTIC: TOP 3 AFTER RERANKING")
                print("="*80)
                for i, ctx in enumerate(contexts[:3], 1):
                    chunk_text = ctx.get('chunk_text', '')[:200]
                    score = ctx.get('score', ctx.get('final_score', 0))
                    file_id = ctx.get('file_id', 'N/A')
                    logger.info(f"      {i}. Score={score:.3f}: {chunk_text[:100]}...")
                    print(f"{i}. Score={score:.3f}, File={file_id}")
                    print(f"   Text: {chunk_text}")
                    print()
                print("="*80 + "\n")
                
                # ✨ EARLY EXIT 4: Top chunk has very high score - skip additional quality scoring
                top_chunk_score = contexts[0].get('score', contexts[0].get('final_score', 0))
                if top_chunk_score > 0.9:
                    logger.info(f"   ✅ Top chunk has very high score ({top_chunk_score:.3f}) - skipping additional quality scoring")
                    use_semantic_quality = False  # Skip semantic quality scoring
            
            performance_metrics['rerank_time'] = (time.time() - rerank_start) * 1000
            
            # ✨ Step 4.5: Semantic Quality Scoring
            logger.info("")
            logger.info("📋 Step 4.5: Semantic quality scoring...")
            semantic_start = time.time()
            
            if use_semantic_quality:
                if contexts:
                    try:
                        contexts_before_quality = len(contexts)
                        contexts = self.semantic_quality_scorer.score_with_semantic_quality(contexts)
                        performance_metrics['semantic_time'] = (time.time() - semantic_start) * 1000
                        logger.info(f"   ✅ Semantic quality scoring complete: {contexts_before_quality} chunks re-scored ({performance_metrics['semantic_time']:.2f}ms)")
                    except Exception as e:
                        logger.warning(f"   ⚠️ Semantic quality scoring failed: {e}")
                        performance_metrics['semantic_time'] = 0.0
                else:
                    logger.info("   ⏭️  No contexts to score")
                    performance_metrics['semantic_time'] = 0.0
            else:
                logger.info("   ⏭️  Semantic quality scoring disabled")
                performance_metrics['semantic_time'] = 0.0
            
            # ✨ Step 4.6: Spatial Enrichment
            logger.info("")
            logger.info("📋 Step 4.6: Spatial enrichment...")
            spatial_start = time.time()
            
            if use_spatial:
                if contexts and include_images is not False:
                    try:
                        # Separate text chunks for spatial enrichment
                        text_chunks = [ctx for ctx in contexts if ctx.get('type') == 'text' or ctx.get('chunk_type') == 'pdf_text']
                        if text_chunks:
                            enriched_text = await self.spatial_retrieval.retrieve_with_spatial_context(
                                text_results=text_chunks,
                                include_nearby_images=True
                            )
                            
                            # Update contexts with enriched text chunks
                            enriched_dict = {ctx.get('chunk_id'): ctx for ctx in enriched_text}
                            for i, ctx in enumerate(contexts):
                                if ctx.get('type') == 'text' or ctx.get('chunk_type') == 'pdf_text':
                                    chunk_id = ctx.get('chunk_id')
                                    if chunk_id in enriched_dict:
                                        contexts[i] = enriched_dict[chunk_id]
                            
                            performance_metrics['spatial_time'] = (time.time() - spatial_start) * 1000
                            logger.info(f"   ✅ Spatial enrichment complete: {len(text_chunks)} text chunks enriched ({performance_metrics['spatial_time']:.2f}ms)")
                        else:
                            logger.info("   ⏭️  No text chunks to enrich")
                            performance_metrics['spatial_time'] = 0.0
                    except Exception as e:
                        logger.warning(f"   ⚠️ Spatial enrichment failed: {e}")
                        performance_metrics['spatial_time'] = 0.0
                elif include_images is False:
                    logger.info("   ⏭️  Spatial enrichment skipped (images disabled)")
                    performance_metrics['spatial_time'] = 0.0
                else:
                    logger.info("   ⏭️  Spatial enrichment skipped (no contexts)")
                    performance_metrics['spatial_time'] = 0.0
            else:
                logger.info("   ⏭️  Spatial enrichment disabled")
                performance_metrics['spatial_time'] = 0.0
            
            # Step 5: Chunk merging
            logger.info("")
            logger.info("📋 Step 5: Chunk merging...")
            
            # DIAGNOSTIC: Show top 3 BEFORE merging
            if merge_chunks and contexts:
                print("\n" + "="*80)
                print("🔍 DIAGNOSTIC: TOP 3 BEFORE CHUNK MERGING")
                print("="*80)
                for i, ctx in enumerate(contexts[:3], 1):
                    chunk_text = ctx.get('chunk_text', '')[:100]
                    score = ctx.get('score', ctx.get('final_score', 0))
                    chunk_id = ctx.get('chunk_id', 'N/A')
                    print(f"{i}. Score={score:.3f}, ChunkID={chunk_id}")
                    print(f"   Text: {chunk_text}")
                    print()
                print("="*80 + "\n")
            
            if merge_chunks:
                logger.info(f"   🔄 Merging small chunks from {len(contexts)} contexts...")
                contexts_before_merge = len(contexts)
                contexts = self.chunk_merger.merge_small_chunks(contexts)
                logger.info(f"   ✅ Chunk merging complete: {contexts_before_merge} → {len(contexts)} contexts")
                
                # DIAGNOSTIC: Show top 3 AFTER merging
                print("\n" + "="*80)
                print("🔍 DIAGNOSTIC: TOP 3 AFTER CHUNK MERGING")
                print("="*80)
                for i, ctx in enumerate(contexts[:3], 1):
                    chunk_text = ctx.get('chunk_text', '')[:100]
                    score = ctx.get('score', ctx.get('final_score', 0))
                    chunk_id = ctx.get('chunk_id', 'N/A')
                    print(f"{i}. Score={score:.3f}, ChunkID={chunk_id}")
                    print(f"   Text: {chunk_text}")
                    print()
                print("="*80 + "\n")
            else:
                logger.info(f"   ⏭️  Chunk merging disabled")
            
            # For comparison questions, we retrieved more but still limit to original top_k for LLM
            # This ensures we have the best chunks after reranking
            final_top_k = top_k  # Always use original top_k for final limit
            logger.info(f"   🔄 Limiting to top {final_top_k} contexts...")
            contexts = contexts[:final_top_k]
            logger.info(f"   ✅ Final context count: {len(contexts)}")
            
            # DIAGNOSTIC: Show top 10 after limiting (before text/image separation)
            print("\n" + "="*80)
            print("🔍 DIAGNOSTIC: TOP 10 AFTER LIMITING (Before separating text/images)")
            print("="*80)
            for i, ctx in enumerate(contexts[:10], 1):
                chunk_text = ctx.get('chunk_text', '')[:150]
                score = ctx.get('score', ctx.get('final_score', 0))
                chunk_id = ctx.get('chunk_id', 'N/A')
                chunk_type = ctx.get('type', 'unknown')
                file_id = ctx.get('file_id', 'N/A')
                print(f"{i}. Score={score:.3f}, Type={chunk_type}, ChunkID={chunk_id}, File={file_id}")
                print(f"   Text: {chunk_text}")
                print()
            print("="*80 + "\n")
            
            # Step 5.5: Context Compression (if contexts are too long)
            # CRITICAL: Compression was deleting good chunks! Disabled or raised threshold significantly
            logger.info("")
            logger.info("📋 Step 5.5: Context compression check...")
            total_context_length = sum(len(ctx.get("chunk_text", "")) for ctx in contexts)
            logger.info(f"   📊 Total context length: {total_context_length} chars")
            
            # RAISED THRESHOLD: Only compress if REALLY long (50KB instead of 8KB)
            # This prevents compression from deleting good chunks that reranking found
            COMPRESSION_THRESHOLD = 50000  # Much higher threshold
            if total_context_length > COMPRESSION_THRESHOLD:
                logger.warning(f"   ⚠️ Context very long ({total_context_length} chars) - compressing (threshold: {COMPRESSION_THRESHOLD})...")
                from .context_compressor import ContextCompressor
                compressor = ContextCompressor()
                # Keep more content (20KB instead of 8KB) to preserve good chunks
                contexts = compressor.compress_contexts(question, contexts, max_length=20000)
                new_length = sum(len(ctx.get('chunk_text', '')) for ctx in contexts)
                logger.info(f"   ✅ Compressed context: {total_context_length} → {new_length} chars ({new_length/total_context_length*100:.1f}%)")
            else:
                logger.info(f"   ✅ Context length acceptable ({total_context_length} chars) - compression skipped (threshold: {COMPRESSION_THRESHOLD})")
            
            # Step 6: Separate text and image sources
            logger.info("")
            logger.info("📋 Step 6: Separating text and image sources...")
            text_sources = [ctx for ctx in contexts if ctx.get('type') in ['text', 'pdf_text', 'transcription']]
            # Only retrieve extracted_image, not full_page_image
            image_sources = [ctx for ctx in contexts if ctx.get('type') == 'extracted_image' or ctx.get('chunk_type') == 'extracted_image']
            logger.info(f"   📄 Text sources: {len(text_sources)}")
            logger.info(f"   🖼️  Image sources (extracted only): {len(image_sources)}")
            
            # DIAGNOSTIC: Show text sources after separation
            print("\n" + "="*80)
            print("🔍 DIAGNOSTIC: TEXT SOURCES (After separation)")
            print(f"Total text sources: {len(text_sources)}")
            print("="*80)
            for i, ctx in enumerate(text_sources[:10], 1):
                chunk_text = ctx.get('chunk_text', '')[:150]
                score = ctx.get('score', ctx.get('final_score', 0))
                chunk_id = ctx.get('chunk_id', 'N/A')
                chunk_type = ctx.get('type', 'unknown')
                file_id = ctx.get('file_id', 'N/A')
                print(f"{i}. Score={score:.3f}, Type={chunk_type}, ChunkID={chunk_id}, File={file_id}")
                print(f"   Text: {chunk_text}")
                print()
            print("="*80 + "\n")
            
            # DIAGNOSTIC: Show what chunks were filtered out (if any)
            if len(text_sources) + len(image_sources) < len(contexts):
                filtered_out = len(contexts) - len(text_sources) - len(image_sources)
                logger.warning(f"   ⚠️ {filtered_out} chunks filtered out (not text or image type)")
                print("\n" + "="*80)
                print(f"🔍 DIAGNOSTIC: FILTERED OUT CHUNKS ({filtered_out} chunks)")
                print("="*80)
                for ctx in contexts:
                    chunk_type = ctx.get('type', 'unknown')
                    if chunk_type not in ['text', 'pdf_text', 'transcription', 'full_page_image', 'extracted_image']:
                        chunk_text = ctx.get('chunk_text', '')[:100]
                        score = ctx.get('score', ctx.get('final_score', 0))
                        chunk_id = ctx.get('chunk_id', 'N/A')
                        print(f"Type={chunk_type}, Score={score:.3f}, ChunkID={chunk_id}")
                        print(f"   Text: {chunk_text}")
                        print()
                print("="*80 + "\n")
            
            # Step 6.0: ALWAYS retrieve images linked to text chunks (using ORM service)
            logger.info("")
            logger.info("📋 Step 6.0: Retrieving linked images...")
            if not db:
                logger.warning("   ⚠️ Database session not available - cannot retrieve linked images")
            elif not text_sources:
                logger.info("   ℹ️  No text sources to link images to")
            else:
                try:
                    # Try to import ImageLinkingService (may not exist in all environments)
                    try:
                        from services.image_linking_service import ImageLinkingService
                        image_linking_service = ImageLinkingService()
                        logger.info("   ✅ ImageLinkingService loaded")
                    except ImportError as e:
                        logger.warning(f"   ⚠️ ImageLinkingService not available: {e}, skipping image linking")
                        image_linking_service = None
                    
                    if not image_linking_service:
                        # Skip image linking if service not available
                        logger.info("   ⏭️  ImageLinkingService not available, skipping image linking")
                    else:
                        # Get chunk IDs from text sources
                        chunk_ids = [ctx.get('chunk_id') for ctx in text_sources if ctx.get('chunk_id')]
                        
                        if not chunk_ids:
                            logger.info(f"   ℹ️  No chunk IDs found in {len(text_sources)} text sources")
                        else:
                            logger.info(f"   🔍 Searching for images linked to {len(chunk_ids)} chunks...")
                        
                            # Get directly linked images (replaces complex SQL query)
                            logger.info(f"      🔍 Querying database for linked images...")
                            linked_image_objects = image_linking_service.get_linked_images_for_chunks(
                                db=db,
                                chunk_ids=chunk_ids,
                                course_id=course_id
                            )
                            logger.info(f"      ✅ Found {len(linked_image_objects)} directly linked images")
                            
                            # Convert to source dicts
                            existing_image_ids = {img.get('chunk_id') for img in image_sources if img.get('chunk_id')}
                            linked_images = []
                            
                            for image in linked_image_objects:
                                # Only include extracted_image, not full_page_image
                                if image.image_type == 'full_page':
                                    continue
                                
                                if image.id in existing_image_ids:
                                    continue
                                
                                image_source = image_linking_service.convert_image_to_source_dict(
                                    image=image,
                                    score=0.9,
                                    source='chunk_linked'
                                )
                                linked_images.append(image_source)
                            
                            # Fallback: Get images on same pages if no direct links found
                            if not linked_images:
                                logger.info(f"      🔄 No direct links found, trying page-level association...")
                                page_images = image_linking_service.get_images_on_same_pages(
                                    db=db,
                                    chunk_ids=chunk_ids,
                                    course_id=course_id
                                )
                                logger.info(f"      ✅ Found {len(page_images)} page-level images")
                                
                                for image in page_images:
                                    # Only include extracted_image, not full_page_image
                                    if image.image_type == 'full_page':
                                        continue
                                    
                                    if image.id in existing_image_ids:
                                        continue
                                    image_source = image_linking_service.convert_image_to_source_dict(
                                        image=image,
                                        score=0.8,
                                        source='page_linked'
                                    )
                                    linked_images.append(image_source)
                                    existing_image_ids.add(image.id)
                            
                            if linked_images:
                                logger.info(f"   ✅ Found {len(linked_images)} linked images (total images: {len(image_sources) + len(linked_images)})")
                                image_sources.extend(linked_images)
                            else:
                                logger.info(f"   ℹ️  No linked images found for {len(chunk_ids)} chunks")
                            
                except Exception as e:
                    logger.error(f"❌ Failed to retrieve linked images: {e}", exc_info=True)
            
            # Step 6.5: Retrieve images from pages with relevant text (page-based retrieval)
            # This addresses the issue where images have zero semantic relevance scores
            # by retrieving images from pages where relevant text was found
            logger.info("")
            logger.info("📋 Step 6.5: Retrieving images from relevant pages (page-based)...")
            
            # Only skip if explicitly disabled (False), not if None or empty string
            if include_images is False:
                logger.info(f"   ⏭️  Images explicitly disabled, skipping page-based retrieval")
            elif not text_sources:
                logger.info(f"   ⏭️  No text sources, skipping page-based retrieval")
            else:
                try:
                    # Get unique page numbers from top text chunks
                    relevant_pages = list(set([
                        ctx.get('page_number') 
                        for ctx in text_sources[:15]  # Top 15 text chunks
                        if ctx.get('page_number') is not None
                    ]))
                    
                    if relevant_pages:
                        logger.info(f"   📄 Found {len(relevant_pages)} relevant pages from top text chunks")
                        logger.info(f"   📄 Pages: {sorted(relevant_pages)[:10]}{'...' if len(relevant_pages) > 10 else ''}")
                        
                        # Get file_id from text sources (if available)
                        file_ids_from_text = list(set([
                            ctx.get('file_id') 
                            for ctx in text_sources[:15]
                            if ctx.get('file_id') is not None
                        ]))
                        
                        # Query Milvus for images on those pages
                        try:
                            from pymilvus import Collection
                            
                            # Get course collection
                            collection = self.milvus_service.init_collection(course_id)
                            
                            # Build query expression for images on relevant pages
                            # Limit to 20 pages to avoid expression too long
                            pages_to_query = sorted(relevant_pages)[:20]
                            
                            # Build page conditions
                            page_conditions = " || ".join([f"page_number == {p}" for p in pages_to_query])
                            
                            # Build full expression
                            file_filter = ""
                            if file_id:
                                file_filter = f" && file_id == {file_id}"
                            elif file_ids_from_text:
                                # If multiple files, use OR condition
                                file_conditions = " || ".join([f"file_id == {fid}" for fid in file_ids_from_text[:5]])
                                file_filter = f" && ({file_conditions})"
                            
                            image_expr = f'course_id == {course_id} && chunk_type == "extracted_image" && ({page_conditions}){file_filter}'
                            
                            logger.info(f"   🔍 Querying Milvus for images on {len(pages_to_query)} pages...")
                            logger.debug(f"   Expression: {image_expr}")
                            
                            # Query images
                            page_images = collection.query(
                                expr=image_expr,
                                output_fields=["chunk_id", "chunk_type", "page_number", "chunk_text", 
                                             "minio_path", "file_id", "image_type"],
                                limit=50  # Get up to 50 images
                            )
                            
                            logger.info(f"   ✅ Found {len(page_images)} images on relevant pages")
                            
                            # Convert to source format and add to image_sources
                            existing_image_ids = {str(img.get('chunk_id')) for img in image_sources if img.get('chunk_id')}
                            added_count = 0
                            
                            for img in page_images:
                                img_chunk_id = img.get('chunk_id')
                                if not img_chunk_id:
                                    continue
                                
                                # Convert to int if it's a string (schema requires int)
                                if isinstance(img_chunk_id, str):
                                    try:
                                        img_chunk_id = int(img_chunk_id)
                                    except (ValueError, TypeError):
                                        logger.warning(f"   ⚠️ Invalid chunk_id format: {img_chunk_id}")
                                        continue
                                
                                img_chunk_id_str = str(img_chunk_id)
                                
                                # Skip if already in image_sources
                                if img_chunk_id_str in existing_image_ids:
                                    continue
                                
                                # Create image source with good score (0.75) since it's from relevant page
                                image_source = {
                                    'chunk_id': img_chunk_id,  # Integer as required by schema
                                    'type': 'extracted_image',
                                    'chunk_type': 'extracted_image',  # Required by schema
                                    'page_number': img.get('page_number'),
                                    'chunk_text': img.get('chunk_text', f"Image on page {img.get('page_number')}"),
                                    'minio_path': img.get('minio_path', ''),
                                    'score': 0.75,  # Good score since from relevant page
                                    'final_score': 0.75,
                                    'file_id': img.get('file_id'),
                                    'course_id': course_id,
                                    'source': 'page_linked_milvus',
                                    'image_type': img.get('image_type', 'extracted')
                                }
                                image_sources.append(image_source)
                                existing_image_ids.add(img_chunk_id_str)
                                added_count += 1
                            
                            logger.info(f"   ✅ Added {added_count} new images from Milvus (total images: {len(image_sources)})")
                            
                        except Exception as e:
                            logger.warning(f"   ⚠️ Failed to query Milvus for page images: {e}")
                            logger.debug(f"   Error details: {str(e)}", exc_info=True)
                    else:
                        logger.info(f"   ℹ️  No pages found in text sources")
                except Exception as e:
                    logger.warning(f"   ⚠️ Page-based image retrieval failed: {e}")
                    logger.debug(f"   Error details: {str(e)}", exc_info=True)
            
            # Step 6.1: Generate presigned URLs for images and enrich with figure_label
            logger.info("")
            logger.info("📋 Step 6.1: Enriching images with metadata and generating URLs...")
            if image_sources:
                logger.info(f"   🔄 Processing {len(image_sources)} images...")
                # Enrich with figure_label from PostgreSQL if database available
                if db:
                    try:
                        try:
                            from services.image_linking_service import ImageLinkingService
                            image_linking_service = ImageLinkingService()
                        except ImportError as e:
                            logger.debug(f"   ⚠️ ImageLinkingService not available for metadata enrichment: {e}")
                            image_linking_service = None
                        
                        if image_linking_service:
                            chunk_ids = [img.get('chunk_id') for img in image_sources if img.get('chunk_id')]
                            if chunk_ids:
                                logger.info(f"   🔍 Fetching metadata for {len(chunk_ids)} images...")
                                # Use ORM service to get metadata
                                image_metadata = image_linking_service.get_image_metadata(db, chunk_ids)
                                logger.info(f"   ✅ Retrieved metadata for {len(image_metadata)} images")
                                
                                # Add figure_label and ensure caption is set
                                enriched_count = 0
                                for img_source in image_sources:
                                    chunk_id = img_source.get('chunk_id')
                                    if chunk_id and chunk_id in image_metadata:
                                        meta = image_metadata[chunk_id]
                                        if meta.get('figure_label'):
                                            img_source['figure_label'] = meta['figure_label']
                                        # Use caption from DB if chunk_text is empty
                                        if not img_source.get('chunk_text') and meta.get('caption'):
                                            img_source['chunk_text'] = meta['caption']
                                        # Also set caption field explicitly for UI
                                        if meta.get('caption'):
                                            img_source['caption'] = meta['caption']
                                        enriched_count += 1
                                logger.info(f"   ✅ Enriched {enriched_count} images with metadata")
                    except Exception as e:
                        logger.warning(f"   ⚠️ Failed to enrich images with metadata: {e}")
                
                # Generate presigned URLs
                logger.info(f"   🔄 Generating presigned URLs...")
                url_count = 0
                for img_source in image_sources:
                    minio_path = img_source.get('minio_path')
                    if minio_path:
                        try:
                            img_source['image_url'] = self._get_presigned_url(minio_path)
                            url_count += 1
                        except Exception as e:
                            logger.warning(f"   ⚠️ Failed to generate presigned URL for {minio_path}: {e}")
                logger.info(f"   ✅ Generated {url_count}/{len(image_sources)} presigned URLs")
            else:
                logger.info(f"   ℹ️  No images to process")
            
            # Step 6.1.5: Balanced multi-signal confidence assessment
            logger.info("")
            logger.info("📋 Step 6.1.5: Assessing answer confidence (multi-signal)...")
            
            confidence_assessment = self._assess_answer_confidence(
                question=question,
                contexts=contexts,
                text_sources=text_sources if 'text_sources' in locals() else contexts,
                crag_evaluation=crag_evaluation if 'crag_evaluation' in locals() else None
            )
            
            confidence_level = confidence_assessment.get('confidence_level', 'high')
            confidence_score = confidence_assessment.get('confidence_score', 1.0)
            logger.info(f"   📊 Confidence: {confidence_level} (score: {confidence_score:.3f})")
            logger.info(f"   📝 Signals: CRAG={confidence_assessment.get('crag_score', 0):.3f}, "
                       f"Reranker={confidence_assessment.get('reranker_score', 0):.3f}, "
                       f"Overlap={confidence_assessment.get('overlap_score', 0):.3f}")
            
            # Only refuse if confidence is VERY low AND all signals are weak
            if confidence_level == 'refuse':
                logger.warning(f"   ⚠️ Very low confidence - all signals weak, refusing to answer")
                return self._refuse_response(
                    question=question,
                    course_id=course_id,
                    confidence_assessment=confidence_assessment,
                    start_time=start_time,
                    conversation_id=actual_conversation_id if 'actual_conversation_id' in locals() else None
                )
            elif confidence_level == 'medium':
                logger.info(f"   ⚠️ Medium confidence - will generate cautious answer")
                # Continue but mark for cautious generation
            else:
                logger.info(f"   ✅ High confidence - proceeding with normal answer generation")
            
            # Step 6.1.7: Conflict Resolution
            logger.info("")
            logger.info("📋 Step 6.1.7: Detecting conflicts in sources...")
            conflict_note = ""
            if text_sources and len(text_sources) > 1:
                try:
                    _, conflict_note = conflict_resolver.resolve_conflicts(
                        chunks=text_sources,
                        question=question
                    )
                    if conflict_note:
                        logger.warning(f"   ⚠️ Conflicts detected - adding note to prompt")
                except Exception as e:
                    logger.warning(f"   ⚠️ Conflict resolution failed: {e}")
            
            # Step 6.2: Generate answer WITH memory context and images
            logger.info("")
            logger.info("📋 Step 6.2: Generating answer with LLM...")
            logger.info(f"   📝 Question: {question[:60]}...")
            logger.info(f"   📄 Text sources: {len(text_sources)}, 🖼️ Image sources: {len(image_sources)}")
            logger.info(f"   💭 Memory: {'Yes' if conversation_memory else 'No'}")
            logger.info(f"   ⚠️  Conflicts: {'Yes' if conflict_note else 'No'}")
            
            # DIAGNOSTIC: Show what we're sending to LLM (BOTH logger and print)
            # Show ALL contexts, not just top 3
            logger.info(f"   📋 ALL {len(contexts)} CONTEXTS BEING SENT TO LLM:")
            print("\n" + "="*80)
            print(f"🔍 DIAGNOSTIC: SENDING TO LLM (ALL {len(contexts)} CONTEXTS)")
            print("="*80)
            for i, ctx in enumerate(contexts, 1):
                chunk_text = ctx.get('chunk_text', '')[:150]
                score = ctx.get('score', ctx.get('final_score', 0))
                file_id = ctx.get('file_id', 'N/A')
                chunk_id = ctx.get('chunk_id', 'N/A')
                chunk_type = ctx.get('type', 'unknown')
                logger.info(f"      {i}. Score={score:.3f}, Type={chunk_type}, ChunkID={chunk_id}: {chunk_text[:100]}...")
                print(f"{i}. Score={score:.3f}, Type={chunk_type}, ChunkID={chunk_id}, File={file_id}")
                print(f"   Text: {chunk_text}")
                print()
            print("="*80 + "\n")
            
            # Also show text_sources separately
            logger.info(f"   📄 Text sources being sent: {len(text_sources)}")
            logger.info(f"   🖼️  Image sources being sent: {len(image_sources)}")
            
            logger.info(f"   🔄 Calling LLM service...")
            
            # Add confidence-aware prompt modification for medium confidence
            use_cautious_prompt = confidence_assessment.get('confidence_level', 'high') == 'medium' if 'confidence_assessment' in locals() else False
            
            # Add conflict note to prompt if conflicts detected
            enhanced_question = question
            if conflict_note:
                enhanced_question = question + "\n\n" + conflict_note
            
            llm_response = self.llm_service.generate_answer(
                enhanced_question, 
                contexts,
                conversation_memory=conversation_memory,
                text_sources=text_sources,
                image_sources=image_sources,
                use_cautious_prompt=use_cautious_prompt
            )
            answer = llm_response["answer"]
            logger.info(f"   ✅ LLM response generated: {len(answer)} chars, {llm_response.get('total_tokens', 0)} tokens")
            logger.info(f"   🤖 Model: {llm_response.get('model', 'unknown')}")
            logger.info(f"   📝 Answer preview: {answer[:150]}...")
            
            # Step 7: Chain of Verification (CoVe) - detect hallucinations
            logger.info("")
            logger.info("📋 Step 7: Chain of Verification (CoVe)...")
            cove_verification = None
            # Check if use_cove is available (from config or parameter)
            use_cove = getattr(settings, 'use_cove', False) if hasattr(settings, 'use_cove') else False
            if use_cove:
                logger.info(f"   🔍 Verifying answer with CoVe...")
                cove_verification = self.cove.verify_answer(question, answer, contexts)
                confidence = cove_verification.get('confidence', 0)
                logger.info(f"   📊 CoVe confidence: {confidence:.3f}")
                
                if not cove_verification.get("is_verified", False):
                    logger.warning(f"   ⚠️ Low confidence ({confidence:.3f}) - applying correction")
                    answer = self.cove.correct_answer_with_verification(
                        question, answer, contexts, cove_verification
                    )
                    logger.info(f"   ✅ CoVe correction applied: {len(answer)} chars")
                else:
                    logger.info(f"   ✅ CoVe verification passed")
            else:
                logger.info(f"   ⏭️  CoVe disabled")
            
            # Step 7.5: Self-reflection & correction (additional validation)
            logger.info("")
            logger.info("📋 Step 7.5: Self-reflection & correction...")
            reflection = None
            if use_self_reflection:
                logger.info(f"   🔍 Validating answer with Self-RAG...")
                reflection = self.self_rag.validate_answer(question, answer, contexts)
                logger.info(f"   📊 Self-RAG scores: {reflection.get('scores', {})}")
                
                if reflection["needs_correction"]:
                    logger.warning("   ⚠️ Answer quality low - applying correction")
                    answer = self.self_rag.correct_answer(question, answer, contexts)
                    logger.info(f"   ✅ Self-RAG correction applied: {len(answer)} chars")
                else:
                    logger.info(f"   ✅ Self-RAG validation passed")
            else:
                logger.info(f"   ⏭️  Self-reflection disabled")
            
            # Step 7.5: Normalize sources BEFORE saving (to ensure page_number and images are included)
            logger.info("")
            logger.info("📋 Step 7.5: Normalizing sources for response and storage...")
            
            # Normalize image sources to ensure all required fields are present
            normalized_image_sources = []
            # Check if image_sources exists and has content
            if 'image_sources' in locals() and image_sources and len(image_sources) > 0:
                logger.info(f"   🔍 Processing {len(image_sources)} image sources for normalization...")
                for img in image_sources:
                    img_source = dict(img)
                    # Ensure chunk_type exists (required by schema)
                    if 'chunk_type' not in img_source:
                        img_source['chunk_type'] = img_source.get('type', 'extracted_image')
                    # Ensure type field exists
                    if 'type' not in img_source:
                        img_source['type'] = img_source.get('chunk_type', 'extracted_image')
                    # Ensure chunk_id is integer (convert from string if needed)
                    if 'chunk_id' in img_source and isinstance(img_source['chunk_id'], str):
                        try:
                            img_source['chunk_id'] = int(img_source['chunk_id'])
                        except (ValueError, TypeError):
                            logger.warning(f"   ⚠️ Invalid chunk_id in image source: {img_source.get('chunk_id')}")
                            continue
                    # Ensure required fields for SourceChunk schema
                    if 'chunk_text' not in img_source:
                        img_source['chunk_text'] = img_source.get('caption', img_source.get('chunk_text', ''))
                    if 'score' not in img_source:
                        img_source['score'] = img_source.get('final_score', 0.75)
                    if 'file_id' not in img_source:
                        img_source['file_id'] = 0
                    # Ensure page_number is preserved
                    if 'page_number' not in img_source:
                        img_source['page_number'] = img.get('page_number')
                    # Add distance field
                    if 'distance' not in img_source:
                        img_source['distance'] = round(1.0 - img_source.get('score', 0.75), 4)
                    normalized_image_sources.append(img_source)
                logger.info(f"   ✅ Normalized {len(normalized_image_sources)} image sources")
            else:
                logger.warning(f"   ⚠️ No image sources to normalize (image_sources in locals: {'image_sources' in locals()}, count: {len(image_sources) if 'image_sources' in locals() and image_sources else 0})")
            
            # Normalize text sources
            normalized_text_sources = []
            if 'text_sources' in locals() and text_sources:
                for txt in text_sources:
                    txt_source = dict(txt)
                    # Ensure chunk_type exists
                    if 'chunk_type' not in txt_source:
                        txt_source['chunk_type'] = txt_source.get('type', 'text')
                    # Ensure chunk_id is integer
                    if 'chunk_id' in txt_source and isinstance(txt_source['chunk_id'], str):
                        try:
                            txt_source['chunk_id'] = int(txt_source['chunk_id'])
                        except (ValueError, TypeError):
                            continue
                    # Ensure page_number is preserved
                    if 'page_number' not in txt_source:
                        txt_source['page_number'] = txt.get('page_number')
                    # Add distance field
                    if 'distance' not in txt_source:
                        txt_source['distance'] = round(1.0 - txt_source.get('score', 0.5), 4)
                    normalized_text_sources.append(txt_source)
            logger.info(f"   ✅ Normalized {len(normalized_text_sources)} text sources")
            
            # Step 8: Store assistant response in database
            logger.info("")
            logger.info("📋 Step 8: Storing response in database...")
            message_id = None
            if db and actual_conversation_id:
                logger.info(f"   💾 Saving to conversation {actual_conversation_id}...")
                logger.info(f"   📸 Saving {len(normalized_image_sources)} images with message...")
                
                # Debug: Log what we're about to save
                if normalized_image_sources:
                    logger.info(f"   📋 Image details:")
                    for i, img in enumerate(normalized_image_sources[:3], 1):  # Show first 3
                        logger.info(f"      {i}. chunk_id={img.get('chunk_id')}, page={img.get('page_number')}, url={'Yes' if img.get('image_url') else 'No'}")
                
                # Ensure we're passing a list, not None
                images_to_save = normalized_image_sources if normalized_image_sources else []
                logger.info(f"   🔍 About to call add_assistant_message with {len(images_to_save)} images (type: {type(images_to_save)})")
                
                assistant_msg = self.chat_history_service.add_assistant_message(
                    db=db,
                    conversation_id=actual_conversation_id,
                    content=answer,
                    sources=normalized_text_sources,
                    image_sources=images_to_save,
                    model=llm_response["model"],
                    response_time_ms=round((time.time() - start_time) * 1000, 2),
                    total_tokens=llm_response["total_tokens"],
                    optimization_info={
                        "query_rewriting": rewrite_strategy if rewrite_strategy else "none",
                        "self_reflection": use_self_reflection,
                        "reflection_scores": reflection["scores"] if reflection else None
                    }
                )
                message_id = assistant_msg.id
                logger.info(f"   ✅ Stored response (message_id: {message_id}) with {len(normalized_image_sources)} images")
            else:
                logger.info(f"   ⏭️  Skipping database storage (db={db is not None}, conversation_id={actual_conversation_id})")
            
            # Step 9: Generate follow-up suggestions (optional)
            logger.info("")
            logger.info("📋 Step 9: Generating follow-up suggestions...")
            follow_up_suggestions = None
            if generate_suggestions:
                logger.info(f"   🔄 Generating suggestions...")
                follow_up_suggestions = self.llm_service.generate_follow_up_suggestions(
                    question, answer
                )
                logger.info(f"   ✅ Generated {len(follow_up_suggestions) if follow_up_suggestions else 0} suggestions")
            else:
                logger.info(f"   ⏭️  Follow-up suggestions disabled")
            
            duration_ms = round((time.time() - start_time) * 1000, 2)
            performance_metrics['total_time'] = duration_ms
            
            logger.info("")
            logger.info("=" * 80)
            logger.info(f"✅ RAG QUERY COMPLETE")
            logger.info(f"⏱️  Total time: {duration_ms}ms ({duration_ms/1000:.2f}s)")
            logger.info(f"📊 Final stats:")
            logger.info(f"   - Contexts: {len(contexts)}")
            logger.info(f"   - Text sources: {len(text_sources)}")
            logger.info(f"   - Image sources: {len(image_sources)}")
            logger.info(f"   - Answer length: {len(answer)} chars")
            logger.info(f"   - Tokens used: {llm_response.get('total_tokens', 0)}")
            logger.info(f"   - Model: {llm_response.get('model', 'unknown')}")
            
            # ⏱️ Performance Breakdown
            if track_performance:
                logger.info("")
                logger.info("⏱️ PERFORMANCE BREAKDOWN:")
                logger.info(f"   - Arabic processing: {performance_metrics['arabic_time']:.2f}ms")
                logger.info(f"   - Search: {performance_metrics['search_time']:.2f}ms")
                logger.info(f"   - Reranking: {performance_metrics['rerank_time']:.2f}ms")
                logger.info(f"   - Semantic scoring: {performance_metrics['semantic_time']:.2f}ms")
                logger.info(f"   - Spatial enrichment: {performance_metrics['spatial_time']:.2f}ms")
                logger.info(f"   - Total: {performance_metrics['total_time']:.2f}ms")
            
            logger.info("=" * 80)
            
            # Ensure all sources have required fields for response schema
            # Add distance field if missing (convert score to distance: distance = 1 - score)
            # Note: normalized_image_sources and normalized_text_sources were already created in Step 7.5
            normalized_sources = []
            for ctx in contexts:
                source = dict(ctx)
                # Ensure page_number is preserved
                if 'page_number' not in source:
                    source['page_number'] = ctx.get('page_number')
                # Ensure distance field exists (required by schema, but optional)
                if 'distance' not in source:
                    # Convert score to distance (distance = 1 - score for cosine similarity)
                    if 'score' in source:
                        source['distance'] = round(1.0 - source['score'], 4)
                    else:
                        source['distance'] = 1.0  # Default distance if no score
                normalized_sources.append(source)
            
            result = {
                "answer": answer,
                "sources": normalized_sources,
                "text_sources": normalized_text_sources if normalized_text_sources else (text_sources if 'text_sources' in locals() else [c for c in contexts if c.get('type') != 'image']),
                "image_sources": normalized_image_sources,
                "has_images": len(normalized_image_sources) > 0,
                "course_id": course_id,
                "question": question,
                "model": llm_response["model"],
                "response_time_ms": duration_ms,
                "total_tokens": llm_response["total_tokens"],
                "conversation_id": actual_conversation_id,
                "message_id": message_id,
                "has_memory": llm_response.get("has_memory", False),
                "follow_up_suggestions": follow_up_suggestions,
                "performance_metrics": performance_metrics if track_performance else None,
                "optimization": {
                    "query_rewriting": rewrite_strategy if rewrite_strategy else "none",
                    "query_expansion": use_query_expansion if use_query_expansion else False,
                    "queries_used": len(queries),
                    "hybrid_search": use_hybrid,
                    "chunk_merging": merge_chunks,
                    "semantic_quality_enabled": use_semantic_quality,
                    "spatial_enrichment_enabled": use_spatial,
                    "crag_evaluation": crag_evaluation,
                    "corrective_search_used": self.crag.should_perform_corrective_search(crag_evaluation) if 'crag_evaluation' in locals() else False,
                    "cove_verification": cove_verification if 'cove_verification' in locals() and cove_verification else None,
                    "cove_confidence": cove_verification.get("confidence", 0.0) if 'cove_verification' in locals() and cove_verification else None,
                    "self_reflection": use_self_reflection,
                    "reflection_scores": reflection["scores"] if reflection else None,
                    "corrected": reflection["needs_correction"] if reflection else False,
                    "memory_used": bool(conversation_memory),
                    "unified_search": use_unified_search,
                    "images_included": len(image_sources) > 0 if 'image_sources' in locals() else False
                }
            }
            
            logger.info(f"✅ Advanced RAG with Memory completed in {duration_ms}ms")
            return result
        
        except Exception as e:
            logger.error(f"❌ Advanced RAG failed: {e}", exc_info=True)
            raise
    
    def _get_presigned_url(self, minio_path: str, expires_seconds: int = 3600) -> Optional[str]:
        """
        Generate presigned URL for MinIO object
        
        Args:
            minio_path: Full MinIO path (e.g., "course-001/images/123/page_001.png")
            expires_seconds: URL expiration time
        
        Returns: Presigned URL or None
        """
        try:
            from minio import Minio
            from config import settings
            
            # Parse MinIO path
            parts = minio_path.split('/', 1)
            if len(parts) != 2:
                logger.error(f"Invalid MinIO path format: {minio_path}")
                return None
            
            bucket_name, object_name = parts
            
            # Create MinIO client
            client = Minio(
                getattr(settings, 'MINIO_ENDPOINT', 'localhost:9000'),
                access_key=getattr(settings, 'MINIO_ACCESS_KEY', 'minioadmin'),
                secret_key=getattr(settings, 'MINIO_SECRET_KEY', 'minioadmin'),
                secure=getattr(settings, 'MINIO_SECURE', False)
            )
            
            # Generate presigned URL
            from datetime import timedelta
            url = client.presigned_get_object(
                bucket_name,
                object_name,
                expires=timedelta(seconds=expires_seconds)
            )
            
            return url
            
        except Exception as e:
            logger.error(f"❌ Failed to generate presigned URL: {e}")
            return None
    
    def _no_results_response(
        self, 
        question: str, 
        course_id: int, 
        start_time: float,
        conversation_id: int = None
    ) -> Dict:
        duration_ms = round((time.time() - start_time) * 1000, 2)
        return {
            "answer": "عذراً، لم أجد معلومات ذات صلة بسؤالك في محتوى المادة الدراسية.",
            "sources": [],
            "course_id": course_id,
            "question": question,
            "model": "none",
            "response_time_ms": duration_ms,
            "total_tokens": 0,
            "conversation_id": conversation_id,
            "message_id": None,
            "has_memory": False,
            "early_exit": "no_contexts"
        }
    
    def _low_confidence_response(
        self,
        question: str,
        course_id: int,
        start_time: float,
        conversation_id: int = None,
        contexts: List[Dict] = None
    ) -> Dict:
        """Response when all contexts have very low scores"""
        duration_ms = round((time.time() - start_time) * 1000, 2)
        return {
            "answer": "عذراً، المعلومات المتاحة ذات صلة ضعيفة بسؤالك. قد لا تكون الإجابة دقيقة تماماً.",
            "sources": contexts[:5] if contexts else [],
            "course_id": course_id,
            "question": question,
            "model": "low_confidence",
            "response_time_ms": duration_ms,
            "total_tokens": 0,
            "conversation_id": conversation_id,
            "message_id": None,
            "has_memory": False,
            "early_exit": "low_confidence_scores"
        }
    
    def _assess_answer_confidence(
        self,
        question: str,
        contexts: List[Dict],
        text_sources: List[Dict] = None,
        crag_evaluation: Dict = None
    ) -> Dict:
        """
        Balanced multi-signal confidence assessment to prevent over-refusal.
        
        Uses multiple signals:
        1. CRAG retrieval quality score
        2. Reranker/top-k similarity scores
        3. Lexical overlap (query vs contexts)
        
        Only refuses when ALL signals are weak (prevents over-refusal).
        
        Returns:
            {
                'confidence_level': 'high' | 'medium' | 'refuse',
                'confidence_score': float (0-1),
                'crag_score': float,
                'reranker_score': float,
                'overlap_score': float,
                'reason': str
            }
        """
        if not contexts:
            return {
                'confidence_level': 'refuse',
                'confidence_score': 0.0,
                'crag_score': 0.0,
                'reranker_score': 0.0,
                'overlap_score': 0.0,
                'reason': 'no_contexts'
            }
        
        # Signal 1: CRAG score
        crag_score = crag_evaluation.get('quality_score', 0.5) if crag_evaluation else 0.5
        
        # Signal 2: Reranker/top-k scores (average of top 5)
        top_contexts = contexts[:5]
        reranker_scores = [ctx.get('score', ctx.get('final_score', 0)) for ctx in top_contexts]
        reranker_avg = sum(reranker_scores) / len(reranker_scores) if reranker_scores else 0.0
        reranker_max = max(reranker_scores) if reranker_scores else 0.0
        reranker_score = (reranker_avg * 0.6) + (reranker_max * 0.4)  # Weighted average
        
        # Signal 3: Lexical overlap (simple word matching)
        question_words = set(question.lower().split())
        overlap_scores = []
        for ctx in top_contexts[:3]:  # Check top 3
            chunk_text = ctx.get('chunk_text', '').lower()
            chunk_words = set(chunk_text.split())
            if question_words:
                overlap = len(question_words & chunk_words) / len(question_words)
                overlap_scores.append(overlap)
        overlap_score = sum(overlap_scores) / len(overlap_scores) if overlap_scores else 0.0
        
        # Combined confidence score (weighted average)
        confidence_score = (
            crag_score * 0.4 +      # CRAG quality
            reranker_score * 0.4 +   # Semantic similarity
            overlap_score * 0.2      # Lexical overlap
        )
        
        # Decision: Only refuse if ALL signals are weak
        # This prevents over-refusal when one signal dips but others are good
        all_signals_weak = (
            crag_score < self.CONFIDENCE_LOW and
            reranker_score < self.CONFIDENCE_LOW and
            overlap_score < 0.1
        )
        
        if all_signals_weak:
            confidence_level = 'refuse'
            reason = 'all_signals_weak'
        elif confidence_score >= self.CONFIDENCE_HIGH:
            confidence_level = 'high'
            reason = 'high_confidence'
        elif confidence_score >= self.CONFIDENCE_MEDIUM:
            confidence_level = 'medium'
            reason = 'medium_confidence'
        else:
            # Even if combined score is low, if at least one signal is decent, allow medium confidence
            if crag_score >= self.CONFIDENCE_MEDIUM or reranker_score >= self.CONFIDENCE_MEDIUM:
                confidence_level = 'medium'
                reason = 'one_signal_acceptable'
            else:
                confidence_level = 'refuse'
                reason = 'low_confidence_all_signals'
        
        return {
            'confidence_level': confidence_level,
            'confidence_score': confidence_score,
            'crag_score': crag_score,
            'reranker_score': reranker_score,
            'overlap_score': overlap_score,
            'reason': reason
        }
    
    def _refuse_response(
        self,
        question: str,
        course_id: int,
        confidence_assessment: Dict,
        start_time: float,
        conversation_id: int = None
    ) -> Dict:
        """Generate refusal response when confidence is very low"""
        duration_ms = round((time.time() - start_time) * 1000, 2)
        
        answer = "لا أملك معلومات كافية في الوثائق المفهرسة للإجابة على هذا السؤال بشكل موثوق."
        
        return {
            "answer": answer,
            "sources": [],
            "text_sources": [],
            "image_sources": [],
            "has_images": False,
            "course_id": course_id,
            "question": question,
            "model": "refusal",
            "response_time_ms": duration_ms,
            "total_tokens": 0,
            "conversation_id": conversation_id,
            "message_id": None,
            "has_memory": False,
            "confidence_assessment": confidence_assessment
        }
    
    def _validate_source_relevance(self, question: str, contexts: List[Dict]) -> Dict:
        """
        Validate that retrieved sources are actually relevant to the question.
        Uses ONLY semantic similarity scores (keyword matching removed for Arabic medical terms).
        
        For educational/internal systems, we use more lenient thresholds:
        - Best source >= 0.6 (60%): definitely relevant
        - Average >= 0.5 (50%): probably relevant
        - Otherwise: not relevant
        
        Returns:
            {
                'is_relevant': bool,
                'reason': str,
                'topic_match_score': float
            }
        """
        if not contexts:
            return {
                'is_relevant': False,
                'reason': 'لا توجد مصادر متاحة للإجابة على السؤال.',
                'topic_match_score': 0.0
            }
        
        # Check top source similarity scores only
        # For educational/internal systems, 0.5 (50%) is a reasonable threshold
        top_sources = contexts[:5]  # Check top 5
        
        # Get scores (handle both 'score' and 'final_score' fields)
        scores = []
        for ctx in top_sources:
            score = ctx.get('score', ctx.get('final_score', 0))
            scores.append(score)
        
        avg_score = sum(scores) / len(scores) if scores else 0.0
        max_score = max(scores) if scores else 0.0
        
        logger.info(f"📊 Source validation: avg={avg_score:.2f}, max={max_score:.2f}, top_5={[f'{s:.2f}' for s in scores]}")
        
        # NEW THRESHOLDS (much more lenient):
        # - If best source > 0.6 (60%): definitely relevant
        # - If average > 0.5 (50%): probably relevant
        # - Otherwise: not relevant
        
        if max_score >= 0.6:
            return {
                'is_relevant': True,
                'reason': f'مصدر عالي الصلة (أفضل نتيجة: {max_score:.0%})',
                'topic_match_score': max_score
            }
        
        if avg_score >= 0.5:
            return {
                'is_relevant': True,
                'reason': f'مصادر متوسطة الصلة (متوسط: {avg_score:.0%})',
                'topic_match_score': avg_score
            }
        
        # Only reject if ALL sources are very low quality
        return {
            'is_relevant': False,
            'reason': f'المصادر ذات صلة ضعيفة (أفضل نتيجة: {max_score:.0%}, متوسط: {avg_score:.0%})',
            'topic_match_score': avg_score
        }
    
    def _normalize_arabic_text(self, text: str) -> str:
        """
        Normalize Arabic text for better matching.
        Removes diacritics, normalizes similar characters, and removes stopwords.
        """
        import unicodedata
        
        # Remove diacritics (tashkeel)
        text = ''.join(
            char for char in unicodedata.normalize('NFD', text)
            if unicodedata.category(char) != 'Mn'
        )
        
        # Normalize similar characters
        replacements = {
            'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ى': 'ي', 'ة': 'ه',
            'ؤ': 'و', 'ئ': 'ي',
            '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
            '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9'
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        # Remove Arabic stopwords (common words that add no meaning)
        arabic_stopwords = {
            'في', 'من', 'الى', 'على', 'هذا', 'هذه', 'ذلك', 'التي', 'الذي',
            'هل', 'لماذا', 'كيف', 'ماذا', 'ما', 'عن', 'بين', 'مع', 'إلى',
            'أن', 'إن', 'كان', 'كانت', 'يكون', 'تكون', 'هو', 'هي', 'هم',
            'ال', 'لل', 'ب', 'ل', 'ك', 'و', 'أو', 'ف', 'ثم', 'إذا', 'إن'
        }
        words = text.split()
        words = [w for w in words if w not in arabic_stopwords and len(w) > 1]
        
        return ' '.join(words)
    
    def _detect_query_complexity(self, question: str) -> str:
        """
        Detect query complexity to decide if expansion is needed.
        Checks patterns first, then handles compound questions.
        
        Returns: 'simple', 'medium', or 'complex'
        """
        question_lower = question.lower()
        
        # Check for simple patterns first (even if long)
        simple_patterns = ['ما هو', 'ما هي', 'ما معنى', 'ما تعريف', 'تعريف', 'define', 'what is']
        if any(question_lower.startswith(pattern) for pattern in simple_patterns):
            # Check if it's a compound question (multiple sub-questions)
            if ' و' in question or ' أو' in question or ',' in question or ' and ' in question_lower or ' or ' in question_lower:
                return 'medium'  # Multiple sub-questions
            # Check length - simple questions are usually short
            if len(question.split()) <= 8:
                return 'simple'
            # Long simple-pattern questions might still be simple if they're just asking for definition
            return 'medium'
        
        # Check for complex patterns (explanations, comparisons, how/why)
        complex_keywords = ['كيف', 'لماذا', 'مقارنة', 'الفرق', 'الاختلاف', 'مقارن', 'شرح', 'تفصيل', 
                          'compare', 'explain', 'how', 'why', 'difference', 'distinguish']
        if any(keyword in question_lower for keyword in complex_keywords):
            return 'complex'
        
        # Medium: everything else (moderate complexity)
        return 'medium'
    
    def _extract_comparison_entities(self, question: str) -> List[str]:
        """
        Extract entities being compared from question.
        
        Example: 
            "Identify three distinct morphological differences between the 
             Permanent Mandibular First Molar and the Second Molar"
            → ["Permanent Mandibular First Molar", "Second Molar"]
        
        Returns: List of 2 entities if found, empty list otherwise
        """
        import re
        
        # Common comparison patterns
        patterns = [
            r'between\s+(?:the\s+)?(.+?)\s+and\s+(?:the\s+)?(.+?)(?:\s+regarding|\s+in|\s+between|\?|$)',
            r'compare\s+(.+?)\s+(?:with|to|and)\s+(.+?)(?:\s+in|\s+regarding|\?|$)',
            r'(.+?)\s+versus\s+(.+?)(?:\s+in|\s+regarding|\?|$)',
            r'(.+?)\s+vs\.?\s+(.+?)(?:\s+in|\s+regarding|\?|$)',
            r'difference\s+between\s+(?:the\s+)?(.+?)\s+and\s+(?:the\s+)?(.+?)(?:\s+in|\s+regarding|\?|$)',
            r'distinguish\s+(?:between\s+)?(?:the\s+)?(.+?)\s+(?:and|from)\s+(?:the\s+)?(.+?)(?:\s+in|\s+regarding|\?|$)',
        ]
        
        question_lower = question.lower()
        for pattern in patterns:
            match = re.search(pattern, question_lower, re.IGNORECASE)
            if match:
                entity1 = match.group(1).strip()
                entity2 = match.group(2).strip()
                
                # Clean up entities (remove trailing punctuation, extra spaces)
                entity1 = re.sub(r'[^\w\s-]+$', '', entity1).strip()
                entity2 = re.sub(r'[^\w\s-]+$', '', entity2).strip()
                
                # Validate entities are not too short or empty
                if len(entity1.split()) >= 2 and len(entity2.split()) >= 1:
                    logger.info(f"   🔍 Extracted comparison entities: '{entity1}' vs '{entity2}'")
                    return [entity1, entity2]
        
        logger.warning(f"   ⚠️ Could not extract comparison entities from question")
        return []
    
    def _detect_anatomical_location(self, question: str) -> Optional[str]:
        """
        Detect anatomical location from question (e.g., mandibular, maxillary).
        
        Returns: 'mandibular', 'maxillary', or None
        """
        question_lower = question.lower()
        
        # Anatomical location keywords
        anatomical_terms = {
            'mandibular': ['mandibular', 'lower', 'inferior', 'سفلي', 'سفلية', 'تحتاني'],
            'maxillary': ['maxillary', 'upper', 'superior', 'علوي', 'علوية', 'فوقاني']
        }
        
        for location, keywords in anatomical_terms.items():
            if any(kw in question_lower for kw in keywords):
                return location
        
        return None
    
    def _extract_important_terms(self, question: str) -> List[str]:
        """
        Extract important terms from question for boosting.
        
        Returns: List of important terms (e.g., ['mandibular', 'molar', 'first'])
        """
        question_lower = question.lower()
        important_terms = []
        
        # Anatomical locations
        if 'mandibular' in question_lower or 'lower' in question_lower:
            important_terms.extend(['mandibular', 'lower'])
        if 'maxillary' in question_lower or 'upper' in question_lower:
            important_terms.extend(['maxillary', 'upper'])
        
        # Tooth types
        if 'molar' in question_lower:
            important_terms.append('molar')
        if 'premolar' in question_lower:
            important_terms.append('premolar')
        if 'incisor' in question_lower:
            important_terms.append('incisor')
        if 'canine' in question_lower:
            important_terms.append('canine')
        
        # Position indicators
        if 'first' in question_lower:
            important_terms.append('first')
        if 'second' in question_lower:
            important_terms.append('second')
        if 'third' in question_lower:
            important_terms.append('third')
        
        # Morphological terms
        morphological_terms = ['morphology', 'morphological', 'structure', 'anatomy', 'shape', 'cusp', 'root']
        for term in morphological_terms:
            if term in question_lower:
                important_terms.append(term)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_terms = []
        for term in important_terms:
            if term not in seen:
                seen.add(term)
                unique_terms.append(term)
        
        return unique_terms
    
    def get_conversation_context(
        self, 
        db: Session, 
        conversation_id: int, 
        memory_size: int = 5
    ) -> List[Dict]:
        """Get conversation history for context"""
        return self.chat_history_service.get_conversation_memory(
            db, conversation_id, memory_size
        )
