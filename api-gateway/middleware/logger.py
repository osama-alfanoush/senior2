"""
Request logging middleware
Logs all incoming requests with timing and metadata
"""
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
import logging
import time
import uuid

logger = logging.getLogger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware to log all requests with timing"""
    
    async def dispatch(self, request: Request, call_next) -> Response:
        """Log request and response"""
        
        # Generate request ID if not present
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        
        # Start timing
        start_time = time.time()
        
        # Log incoming request
        logger.info(
            f"→ {request.method} {request.url.path}",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": str(request.url.path),
                "query_params": dict(request.query_params),
                "client_host": request.client.host if request.client else "unknown",
                "user_agent": request.headers.get("user-agent", "unknown")
            }
        )
        
        # Process request
        try:
            response = await call_next(request)
        except Exception as exc:
            # Log exception
            process_time = time.time() - start_time
            logger.error(
                f"✗ {request.method} {request.url.path} - ERROR in {process_time:.3f}s",
                extra={
                    "request_id": request_id,
                    "error": str(exc),
                    "process_time": process_time
                },
                exc_info=True
            )
            raise
        
        # Calculate processing time
        process_time = time.time() - start_time
        
        # Add request ID to response headers
        response.headers["X-Request-ID"] = request_id
        
        # Log response
        log_level = logging.INFO if response.status_code < 400 else logging.WARNING
        status_icon = "✓" if response.status_code < 400 else "✗"
        
        logger.log(
            log_level,
            f"{status_icon} {request.method} {request.url.path} - {response.status_code} in {process_time:.3f}s",
            extra={
                "request_id": request_id,
                "status_code": response.status_code,
                "process_time": process_time,
                "response_size": response.headers.get("content-length", "unknown")
            }
        )
        
        return response
