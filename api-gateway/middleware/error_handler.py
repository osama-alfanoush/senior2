"""
Error handling middleware for API Gateway
Modern exception handling with detailed logging
"""
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
import logging
import traceback
from typing import Union

logger = logging.getLogger(__name__)


class GatewayException(Exception):
    """Custom exception for API Gateway"""
    def __init__(
        self,
        status_code: int,
        detail: str,
        error_code: str = "GATEWAY_ERROR"
    ):
        self.status_code = status_code
        self.detail = detail
        self.error_code = error_code
        super().__init__(self.detail)


def setup_error_handlers(app: FastAPI) -> None:
    """Setup all error handlers for the application"""
    
    @app.exception_handler(GatewayException)
    async def gateway_exception_handler(
        request: Request,
        exc: GatewayException
    ) -> JSONResponse:
        """Handle custom Gateway exceptions"""
        logger.error(
            f"Gateway Exception: {exc.error_code} - {exc.detail}",
            extra={
                "error_code": exc.error_code,
                "status_code": exc.status_code,
                "path": request.url.path,
                "method": request.method
            }
        )
        
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "detail": exc.detail,
                "path": str(request.url.path),
                "method": request.method
            }
        )
    
    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException
    ) -> JSONResponse:
        """Handle HTTP exceptions"""
        logger.warning(
            f"HTTP {exc.status_code}: {exc.detail}",
            extra={
                "status_code": exc.status_code,
                "path": request.url.path,
                "method": request.method
            }
        )
        
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": "HTTP_ERROR",
                "detail": exc.detail,
                "path": str(request.url.path),
                "method": request.method
            }
        )
    
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError
    ) -> JSONResponse:
        """Handle request validation errors"""
        logger.warning(
            f"Validation Error: {exc.errors()}",
            extra={
                "errors": exc.errors(),
                "path": request.url.path,
                "method": request.method
            }
        )
        
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "VALIDATION_ERROR",
                "detail": "Request validation failed",
                "errors": exc.errors(),
                "path": str(request.url.path)
            }
        )
    
    @app.exception_handler(Exception)
    async def general_exception_handler(
        request: Request,
        exc: Exception
    ) -> JSONResponse:
        """Handle unexpected exceptions"""
        # Log full traceback
        logger.error(
            f"Unexpected Error: {str(exc)}",
            extra={
                "error_type": type(exc).__name__,
                "path": request.url.path,
                "method": request.method
            },
            exc_info=True
        )
        
        # In production, don't expose internal errors
        try:
            from config import settings
            debug_mode = settings.DEBUG
        except:
            debug_mode = False
        
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "INTERNAL_SERVER_ERROR",
                "detail": "An unexpected error occurred",
                "debug_info": str(exc) if debug_mode else None,
                "path": str(request.url.path)
            }
        )
