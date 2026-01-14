"""
Observability and Tracing Module
Provides distributed tracing, metrics, and structured logging
"""
import logging
import time
from typing import Dict, Optional, Any
from functools import wraps
from contextlib import contextmanager

try:
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    
    # Initialize tracer provider
    resource = Resource.create({"service.name": "rag-service"})
    trace.set_tracer_provider(TracerProvider(resource=resource))
    
    # Add console exporter for development
    console_exporter = ConsoleSpanExporter()
    trace.get_tracer_provider().add_span_processor(
        BatchSpanProcessor(console_exporter)
    )
    
    # Add OTLP exporter if OTLP endpoint is configured
    try:
        import os
        otlp_endpoint = os.getenv("OTLP_ENDPOINT")
        if otlp_endpoint:
            otlp_exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
            trace.get_tracer_provider().add_span_processor(
                BatchSpanProcessor(otlp_exporter)
            )
    except Exception:
        pass
    
    TRACING_AVAILABLE = True
    tracer = trace.get_tracer(__name__)
except ImportError:
    TRACING_AVAILABLE = False
    tracer = None
    logging.warning("OpenTelemetry not available. Install with: pip install opentelemetry-api opentelemetry-sdk")

logger = logging.getLogger(__name__)


class ObservabilityMixin:
    """Mixin class for adding observability to services"""
    
    @staticmethod
    def trace_span(name: str, attributes: Optional[Dict[str, Any]] = None):
        """Decorator for tracing function calls"""
        def decorator(func):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                if not TRACING_AVAILABLE:
                    return await func(*args, **kwargs)
                
                with tracer.start_as_current_span(name) as span:
                    if attributes:
                        for key, value in attributes.items():
                            span.set_attribute(key, str(value))
                    
                    try:
                        start_time = time.time()
                        result = await func(*args, **kwargs)
                        duration = (time.time() - start_time) * 1000
                        
                        span.set_attribute("duration_ms", duration)
                        span.set_status(Status(StatusCode.OK))
                        return result
                    except Exception as e:
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        span.record_exception(e)
                        raise
            
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                if not TRACING_AVAILABLE:
                    return func(*args, **kwargs)
                
                with tracer.start_as_current_span(name) as span:
                    if attributes:
                        for key, value in attributes.items():
                            span.set_attribute(key, str(value))
                    
                    try:
                        start_time = time.time()
                        result = func(*args, **kwargs)
                        duration = (time.time() - start_time) * 1000
                        
                        span.set_attribute("duration_ms", duration)
                        span.set_status(Status(StatusCode.OK))
                        return result
                    except Exception as e:
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        span.record_exception(e)
                        raise
            
            if hasattr(func, '__code__') and func.__code__.co_flags & 0x80:  # CO_COROUTINE
                return async_wrapper
            else:
                return sync_wrapper
        return decorator
    
    @staticmethod
    @contextmanager
    def trace_context(name: str, attributes: Optional[Dict[str, Any]] = None):
        """Context manager for tracing code blocks"""
        if not TRACING_AVAILABLE:
            yield
            return
        
        with tracer.start_as_current_span(name) as span:
            if attributes:
                for key, value in attributes.items():
                    span.set_attribute(key, str(value))
            
            start_time = time.time()
            try:
                yield span
                duration = (time.time() - start_time) * 1000
                span.set_attribute("duration_ms", duration)
                span.set_status(Status(StatusCode.OK))
            except Exception as e:
                duration = (time.time() - start_time) * 1000
                span.set_attribute("duration_ms", duration)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.record_exception(e)
                raise


class PerformanceMetrics:
    """Track performance metrics for RAG pipeline"""
    
    def __init__(self):
        self.metrics = {
            'retrieval_time': [],
            'reranking_time': [],
            'generation_time': [],
            'total_time': [],
            'tokens_used': [],
            'sources_retrieved': [],
            'sources_used': []
        }
    
    def record(self, metric_name: str, value: float):
        """Record a metric value"""
        if metric_name in self.metrics:
            self.metrics[metric_name].append(value)
    
    def get_stats(self, metric_name: str) -> Dict[str, float]:
        """Get statistics for a metric"""
        values = self.metrics.get(metric_name, [])
        if not values:
            return {}
        
        sorted_values = sorted(values)
        n = len(sorted_values)
        
        return {
            'count': n,
            'min': min(values),
            'max': max(values),
            'mean': sum(values) / n,
            'p50': sorted_values[n // 2] if n > 0 else 0,
            'p95': sorted_values[int(n * 0.95)] if n > 0 else 0,
            'p99': sorted_values[int(n * 0.99)] if n > 0 else 0
        }
    
    def get_all_stats(self) -> Dict[str, Dict[str, float]]:
        """Get statistics for all metrics"""
        return {
            name: self.get_stats(name)
            for name in self.metrics.keys()
        }
    
    def reset(self):
        """Reset all metrics"""
        for key in self.metrics:
            self.metrics[key] = []


# Global metrics instance
performance_metrics = PerformanceMetrics()

