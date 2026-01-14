"""
Streaming Response Service
Provides streaming responses for better perceived latency
"""
import json
import logging
from typing import AsyncGenerator, Dict, List, Optional
from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)


class StreamingRAGService:
    """Wrapper for RAG service that supports streaming"""
    
    def __init__(self, rag_service):
        self.rag_service = rag_service
    
    async def query_stream(
        self,
        question: str,
        course_id: int,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """
        Stream RAG query results
        
        Yields Server-Sent Events (SSE) formatted messages
        """
        try:
            # Step 1: Retrieval status
            yield self._format_sse({
                'status': 'retrieving',
                'message': 'جاري البحث في المصادر...'
            })
            
            # We need to intercept the RAG pipeline to stream intermediate results
            # For now, we'll stream status updates and then the final answer
            
            # Step 2: Query processing
            yield self._format_sse({
                'status': 'processing',
                'message': 'جاري معالجة السؤال...'
            })
            
            # Step 3: Retrieval (simulated - in full implementation, intercept actual retrieval)
            yield self._format_sse({
                'status': 'retrieving',
                'message': 'جاري استرجاع المصادر ذات الصلة...'
            })
            
            # Step 4: Reranking
            yield self._format_sse({
                'status': 'reranking',
                'message': 'جاري إعادة ترتيب النتائج...'
            })
            
            # Step 5: Generation (stream LLM response)
            yield self._format_sse({
                'status': 'generating',
                'message': 'جاري توليد الإجابة...'
            })
            
            # Execute actual RAG query
            result = await self.rag_service.query(
                question=question,
                course_id=course_id,
                **kwargs
            )
            
            # Stream sources first
            if result.get('sources'):
                yield self._format_sse({
                    'status': 'sources',
                    'sources': result['sources'][:5],  # Top 5 sources
                    'count': len(result['sources'])
                })
            
            # Stream answer in chunks (simulate streaming)
            answer = result.get('answer', '')
            chunk_size = 50  # Characters per chunk
            
            for i in range(0, len(answer), chunk_size):
                chunk = answer[i:i+chunk_size]
                yield self._format_sse({
                    'status': 'answer_chunk',
                    'chunk': chunk,
                    'is_complete': i + chunk_size >= len(answer)
                })
            
            # Final result
            yield self._format_sse({
                'status': 'complete',
                'answer': answer,
                'sources': result.get('sources', []),
                'response_time_ms': result.get('response_time_ms', 0),
                'total_tokens': result.get('total_tokens', 0)
            })
        
        except Exception as e:
            logger.error(f"Streaming error: {e}", exc_info=True)
            yield self._format_sse({
                'status': 'error',
                'error': str(e)
            })
    
    def _format_sse(self, data: Dict) -> str:
        """Format data as Server-Sent Event"""
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    
    async def stream_ollama_response(
        self,
        ollama_url: str,
        model: str,
        prompt: str
    ) -> AsyncGenerator[str, None]:
        """
        Stream LLM response token by token from Ollama
        
        True token streaming - yields tokens as they're generated
        """
        import httpx
        import json
        
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream(
                    "POST",
                    f"{ollama_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": True  # Enable streaming
                    }
                ) as response:
                    response.raise_for_status()
                    
                    async for line in response.aiter_lines():
                        if line:
                            try:
                                data = json.loads(line)
                                if "response" in data:
                                    yield self._format_sse({
                                        'type': 'token',
                                        'chunk': data["response"]
                                    })
                                if data.get("done", False):
                                    break
                            except json.JSONDecodeError:
                                continue
        
        except Exception as e:
            logger.error(f"Ollama streaming error: {e}")
            yield self._format_sse({
                'type': 'error',
                'error': str(e)
            })

