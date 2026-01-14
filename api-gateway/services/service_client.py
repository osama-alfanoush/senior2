"""
HTTP Client for proxying requests to microservices
Modern async HTTP client with proper error handling and logging
"""
import httpx
from typing import Optional, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)


class ServiceClient:
    """
    HTTP client for communicating with microservices
    Handles request proxying, retries, timeouts, and error handling
    """
    
    def __init__(self, timeout: int = 300):
        self.timeout = timeout
    
    async def proxy_request(
        self,
        service_url: str,
        endpoint: str,
        method: str = "GET",
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """
        Proxy HTTP request to a microservice
        
        Args:
            service_url: Base URL of the microservice
            endpoint: API endpoint path (e.g., '/auth/login')
            method: HTTP method (GET, POST, PUT, DELETE, PATCH)
            json_data: JSON payload for request body
            files: Files for multipart/form-data upload
            data: Form data fields (non-file) for multipart form
            headers: HTTP headers to add or forward
            params: Query parameters
            
        Returns:
            Tuple of (response_data, status_code)
        """
        url = f"{service_url}{endpoint}"
        method = method.upper()
        
        logger.debug(
            f"Proxying {method} request to {url}",
            extra={
                "method": method,
                "url": url,
                "params": params,
                "headers": list(headers.keys()) if headers else None
            }
        )
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
                request_args = {
                    "headers": headers or {},
                    "params": params,
                }
                
                if method == "GET":
                    response = await client.get(url, **request_args)
                
                elif method == "POST":
                    if files:
                        # Multipart form data with files
                        multipart = {}
                        
                        # Add form data fields
                        if data:
                            for key, value in data.items():
                                multipart[key] = (None, str(value))
                        
                        # Add files (already in tuple format from routes)
                        for key, file_info in files.items():
                            multipart[key] = file_info
                        
                        logger.debug(f"Sending multipart form with keys: {list(multipart.keys())}")
                        response = await client.post(url, files=multipart, **request_args)
                    
                    elif json_data:
                        response = await client.post(url, json=json_data, **request_args)
                    
                    elif data:
                        # Form data without files
                        response = await client.post(url, data=data, **request_args)
                    
                    else:
                        # POST without body
                        response = await client.post(url, **request_args)
                
                elif method == "PUT":
                    if json_data:
                        response = await client.put(url, json=json_data, **request_args)
                    else:
                        response = await client.put(url, **request_args)
                
                elif method == "DELETE":
                    response = await client.delete(url, **request_args)
                
                elif method == "PATCH":
                    if json_data:
                        response = await client.patch(url, json=json_data, **request_args)
                    else:
                        response = await client.patch(url, **request_args)
                
                else:
                    logger.error(f"Unsupported HTTP method: {method}")
                    return {
                        "error": "UNSUPPORTED_METHOD",
                        "detail": f"HTTP method {method} is not supported"
                    }, 400
                
                # Parse response
                try:
                    response_data = response.json()
                except ValueError:
                    # Not JSON response
                    response_data = {
                        "message": response.text,
                        "status": "success" if response.status_code < 400 else "error"
                    }
                
                logger.debug(
                    f"Received response from {url}",
                    extra={
                        "status_code": response.status_code,
                        "url": url
                    }
                )
                
                return response_data, response.status_code
        
        except httpx.TimeoutException:
            logger.error(f"Timeout when calling {url} (timeout: {self.timeout}s)")
            return {
                "error": "SERVICE_TIMEOUT",
                "detail": f"Request timed out after {self.timeout}s"
            }, 504
        
        except httpx.ConnectError:
            logger.error(f"Connection error when calling {url}")
            return {
                "error": "SERVICE_UNAVAILABLE",
                "detail": f"Cannot connect to {service_url}"
            }, 503
        
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error when calling {url}: {e}")
            return {
                "error": "HTTP_ERROR",
                "detail": str(e)
            }, e.response.status_code
        
        except Exception as e:
            logger.error(f"Unexpected error calling {url}: {str(e)}", exc_info=True)
            return {
                "error": "PROXY_ERROR",
                "detail": f"Failed to proxy request: {str(e)}"
            }, 500


# Global service client instance
service_client = ServiceClient()
