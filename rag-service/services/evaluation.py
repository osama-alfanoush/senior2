"""
RAG Evaluation Framework
Tracks metrics for retrieval quality, answer faithfulness, and relevance
"""
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import json

logger = logging.getLogger(__name__)


@dataclass
class RAGMetrics:
    """Metrics for RAG evaluation"""
    retrieval_precision_at_k: float = 0.0  # Are retrieved docs relevant?
    answer_faithfulness: float = 0.0         # Does answer match sources?
    answer_relevance: float = 0.0           # Does answer address question?
    latency_p50_ms: float = 0.0
    latency_p99_ms: float = 0.0
    sources_used_count: int = 0
    tokens_used: int = 0
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'retrieval_precision_at_k': self.retrieval_precision_at_k,
            'answer_faithfulness': self.answer_faithfulness,
            'answer_relevance': self.answer_relevance,
            'latency_p50_ms': self.latency_p50_ms,
            'latency_p99_ms': self.latency_p99_ms,
            'sources_used_count': self.sources_used_count,
            'tokens_used': self.tokens_used,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }


@dataclass
class QAPair:
    """Question-Answer pair for evaluation"""
    question: str
    expected_answer: str
    course_id: int
    relevant_chunk_ids: Optional[List[int]] = None  # Ground truth relevant chunks


class RAGEvaluator:
    """Evaluates RAG system performance"""
    
    def __init__(self):
        self.metrics_history: List[RAGMetrics] = []
    
    def evaluate_response(
        self,
        question: str,
        answer: str,
        sources: List[Dict],
        expected_answer: Optional[str] = None,
        relevant_chunk_ids: Optional[List[int]] = None,
        latency_ms: float = 0.0,
        tokens_used: int = 0
    ) -> RAGMetrics:
        """
        Evaluate a single RAG response
        
        Args:
            question: User question
            answer: Generated answer
            sources: Retrieved sources
            expected_answer: Ground truth answer (optional)
            relevant_chunk_ids: Ground truth relevant chunk IDs (optional)
            latency_ms: Response latency in milliseconds
            tokens_used: Number of tokens used
        
        Returns:
            RAGMetrics object
        """
        # Calculate retrieval precision
        retrieval_precision = self._calculate_retrieval_precision(
            sources, relevant_chunk_ids
        )
        
        # Calculate answer faithfulness (does answer match sources?)
        faithfulness = self._calculate_faithfulness(answer, sources)
        
        # Calculate answer relevance (does answer address question?)
        relevance = self._calculate_relevance(question, answer, expected_answer)
        
        metrics = RAGMetrics(
            retrieval_precision_at_k=retrieval_precision,
            answer_faithfulness=faithfulness,
            answer_relevance=relevance,
            latency_p50_ms=latency_ms,  # Will be aggregated later
            latency_p99_ms=latency_ms,
            sources_used_count=len(sources),
            tokens_used=tokens_used
        )
        
        self.metrics_history.append(metrics)
        return metrics
    
    def _calculate_retrieval_precision(
        self,
        sources: List[Dict],
        relevant_chunk_ids: Optional[List[int]] = None
    ) -> float:
        """
        Calculate precision@k for retrieval
        
        Precision = (Relevant retrieved) / (Total retrieved)
        """
        if not sources:
            return 0.0
        
        if relevant_chunk_ids is None:
            # If no ground truth, use score-based heuristic
            # Assume chunks with score > 0.7 are relevant
            relevant_count = sum(
                1 for s in sources
                if s.get('score', 0) > 0.7
            )
            return relevant_count / len(sources)
        
        # With ground truth, calculate actual precision
        retrieved_ids = {s.get('chunk_id') for s in sources if s.get('chunk_id')}
        relevant_retrieved = len(retrieved_ids & set(relevant_chunk_ids))
        
        return relevant_retrieved / len(sources) if sources else 0.0
    
    def _calculate_faithfulness(self, answer: str, sources: List[Dict]) -> float:
        """
        Calculate how faithful the answer is to the sources
        
        Uses embedding similarity for better accuracy (especially for Arabic)
        Falls back to word overlap if embedding service unavailable
        """
        if not sources:
            return 0.0
        
        # Try embedding-based similarity first
        try:
            # Import embedding service
            from services.embedding_service import EmbeddingService
            import numpy as np
            
            embedding_service = EmbeddingService()
            
            # Combine source texts
            source_text = " ".join([
                s.get('chunk_text', '')[:500] 
                for s in sources[:5]
            ])
            
            # Generate embeddings
            answer_emb = np.array(embedding_service.embed_query(answer[:1000]))
            source_emb = np.array(embedding_service.embed_query(source_text[:2000]))
            
            # Cosine similarity
            norm_a = np.linalg.norm(answer_emb)
            norm_s = np.linalg.norm(source_emb)
            
            if norm_a > 0 and norm_s > 0:
                similarity = np.dot(answer_emb, source_emb) / (norm_a * norm_s)
                return float(max(0.0, similarity))
            else:
                return 0.0
        
        except Exception as e:
            # Fallback to word overlap
            logger.debug(f"Embedding-based faithfulness failed, using word overlap: {e}")
            return self._word_overlap_faithfulness(answer, sources)
    
    def _word_overlap_faithfulness(self, answer: str, sources: List[Dict]) -> float:
        """Fallback: word overlap for faithfulness"""
        if not sources:
            return 0.0
        
        # Extract key terms from answer
        answer_terms = set(answer.lower().split())
        
        # Extract key terms from sources
        source_terms = set()
        for source in sources[:5]:  # Check top 5 sources
            chunk_text = source.get('chunk_text', '').lower()
            source_terms.update(chunk_text.split())
        
        # Calculate overlap
        if not answer_terms:
            return 0.0
        
        overlap = len(answer_terms & source_terms)
        return min(overlap / len(answer_terms), 1.0)
    
    def _calculate_relevance(
        self,
        question: str,
        answer: str,
        expected_answer: Optional[str] = None
    ) -> float:
        """
        Calculate how relevant the answer is to the question
        
        If expected_answer provided, compare with it
        Otherwise, use keyword overlap between question and answer
        """
        if expected_answer:
            # Compare with expected answer using simple similarity
            answer_terms = set(answer.lower().split())
            expected_terms = set(expected_answer.lower().split())
            
            if not expected_terms:
                return 0.0
            
            overlap = len(answer_terms & expected_terms)
            return min(overlap / len(expected_terms), 1.0)
        
        # Use question-answer overlap
        question_terms = set(question.lower().split())
        answer_terms = set(answer.lower().split())
        
        if not question_terms:
            return 0.0
        
        # Check if answer addresses question keywords
        overlap = len(question_terms & answer_terms)
        return min(overlap / len(question_terms), 1.0)
    
    def aggregate_metrics(self, window_size: Optional[int] = None) -> Dict:
        """
        Aggregate metrics over history
        
        Args:
            window_size: Number of recent metrics to aggregate (None = all)
        
        Returns:
            Dictionary with aggregated statistics
        """
        metrics_to_aggregate = self.metrics_history
        if window_size:
            metrics_to_aggregate = self.metrics_history[-window_size:]
        
        if not metrics_to_aggregate:
            return {}
        
        latencies = [m.latency_p50_ms for m in metrics_to_aggregate]
        latencies_sorted = sorted(latencies)
        n = len(latencies_sorted)
        
        return {
            'count': n,
            'avg_retrieval_precision': sum(m.retrieval_precision_at_k for m in metrics_to_aggregate) / n,
            'avg_faithfulness': sum(m.answer_faithfulness for m in metrics_to_aggregate) / n,
            'avg_relevance': sum(m.answer_relevance for m in metrics_to_aggregate) / n,
            'latency_p50_ms': latencies_sorted[n // 2] if n > 0 else 0,
            'latency_p95_ms': latencies_sorted[int(n * 0.95)] if n > 0 else 0,
            'latency_p99_ms': latencies_sorted[int(n * 0.99)] if n > 0 else 0,
            'avg_sources_used': sum(m.sources_used_count for m in metrics_to_aggregate) / n,
            'avg_tokens_used': sum(m.tokens_used for m in metrics_to_aggregate) / n
        }
    
    async def run_evaluation(
        self,
        golden_dataset: List[QAPair],
        rag_service,
        **rag_kwargs
    ) -> Dict:
        """
        Run evaluation against golden dataset
        
        Args:
            golden_dataset: List of QAPair objects
            rag_service: RAGService instance
            **rag_kwargs: Additional arguments for rag_service.query
        
        Returns:
            Aggregated evaluation results
        """
        logger.info(f"Running evaluation on {len(golden_dataset)} examples")
        
        results = []
        for i, qa_pair in enumerate(golden_dataset):
            try:
                # Query RAG service
                response = await rag_service.query(
                    question=qa_pair.question,
                    course_id=qa_pair.course_id,
                    **rag_kwargs
                )
                
                # Evaluate response
                metrics = self.evaluate_response(
                    question=qa_pair.question,
                    answer=response.get('answer', ''),
                    sources=response.get('sources', []),
                    expected_answer=qa_pair.expected_answer,
                    relevant_chunk_ids=qa_pair.relevant_chunk_ids,
                    latency_ms=response.get('response_time_ms', 0),
                    tokens_used=response.get('total_tokens', 0)
                )
                
                results.append(metrics)
                
                if (i + 1) % 10 == 0:
                    logger.info(f"Evaluated {i + 1}/{len(golden_dataset)} examples")
            
            except Exception as e:
                logger.error(f"Error evaluating example {i}: {e}")
                continue
        
        # Aggregate results
        aggregated = self.aggregate_metrics()
        
        logger.info(f"Evaluation complete. Results: {json.dumps(aggregated, indent=2)}")
        
        return {
            'individual_results': [m.to_dict() for m in results],
            'aggregated_metrics': aggregated,
            'total_examples': len(golden_dataset),
            'successful_evaluations': len(results)
        }
    
    def save_metrics(self, filepath: str):
        """Save metrics history to file"""
        with open(filepath, 'w') as f:
            json.dump(
                [m.to_dict() for m in self.metrics_history],
                f,
                indent=2
            )
        logger.info(f"Saved {len(self.metrics_history)} metrics to {filepath}")
    
    def load_metrics(self, filepath: str):
        """Load metrics history from file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.metrics_history = [
            RAGMetrics(**m) for m in data
        ]
        logger.info(f"Loaded {len(self.metrics_history)} metrics from {filepath}")


# Global evaluator instance
evaluator = RAGEvaluator()

