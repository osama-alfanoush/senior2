"""
Circuit Breaker Implementation
Prevents cascading failures by opening circuit after repeated failures
"""
import logging
import time
from typing import Callable, Any, Optional
from enum import Enum
from functools import wraps

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Circuit open, failing fast
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreakerError(Exception):
    """Raised when circuit breaker is open"""
    pass


class CircuitBreaker:
    """
    Circuit breaker pattern implementation
    
    States:
    - CLOSED: Normal operation, requests pass through
    - OPEN: Too many failures, requests fail fast
    - HALF_OPEN: Testing recovery, allow limited requests
    """
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 60,
        expected_exception: type = Exception,
        name: str = "circuit_breaker"
    ):
        """
        Initialize circuit breaker
        
        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Seconds to wait before attempting recovery
            expected_exception: Exception type that counts as failure
            name: Name for logging
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        self.name = name
        
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
        self.success_count = 0  # For half-open state
    
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Execute function with circuit breaker protection
        
        Args:
            func: Function to execute
            *args, **kwargs: Arguments for function
        
        Returns:
            Function result
        
        Raises:
            CircuitBreakerError: If circuit is open
        """
        # Check if circuit should transition
        self._check_state_transition()
        
        # If circuit is open, fail fast
        if self.state == CircuitState.OPEN:
            logger.warning(f"Circuit breaker '{self.name}' is OPEN - failing fast")
            raise CircuitBreakerError(
                f"Circuit breaker '{self.name}' is open. Service unavailable."
            )
        
        # Execute function
        try:
            result = func(*args, **kwargs)
            
            # Success - reset failure count
            self._on_success()
            return result
        
        except self.expected_exception as e:
            # Failure - increment failure count
            self._on_failure()
            raise
    
    async def call_async(self, func: Callable, *args, **kwargs) -> Any:
        """Async version of call"""
        self._check_state_transition()
        
        if self.state == CircuitState.OPEN:
            logger.warning(f"Circuit breaker '{self.name}' is OPEN - failing fast")
            raise CircuitBreakerError(
                f"Circuit breaker '{self.name}' is open. Service unavailable."
            )
        
        try:
            result = await func(*args, **kwargs)
            self._on_success()
            return result
        except self.expected_exception as e:
            self._on_failure()
            raise
    
    def _on_success(self):
        """Handle successful call"""
        if self.state == CircuitState.HALF_OPEN:
            # In half-open, need multiple successes to close
            self.success_count += 1
            if self.success_count >= 2:  # Require 2 successes to close
                logger.info(f"Circuit breaker '{self.name}' recovered - closing circuit")
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                self.success_count = 0
        else:
            # Reset failure count on success
            self.failure_count = 0
    
    def _on_failure(self):
        """Handle failed call"""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        logger.warning(
            f"Circuit breaker '{self.name}' failure count: {self.failure_count}/{self.failure_threshold}"
        )
        
        if self.failure_count >= self.failure_threshold:
            logger.error(f"Circuit breaker '{self.name}' opened due to {self.failure_count} failures")
            self.state = CircuitState.OPEN
    
    def _check_state_transition(self):
        """Check if circuit state should transition"""
        if self.state == CircuitState.OPEN:
            # Check if recovery timeout has passed
            if self.last_failure_time:
                elapsed = time.time() - self.last_failure_time
                if elapsed >= self.recovery_timeout:
                    logger.info(f"Circuit breaker '{self.name}' entering HALF_OPEN state")
                    self.state = CircuitState.HALF_OPEN
                    self.success_count = 0
    
    def reset(self):
        """Manually reset circuit breaker"""
        logger.info(f"Circuit breaker '{self.name}' manually reset")
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
    
    def get_state(self) -> CircuitState:
        """Get current circuit state"""
        return self.state
    
    async def health_check(self, check_fn: Callable) -> bool:
        """
        Proactive health check to potentially close circuit early
        
        Args:
            check_fn: Async function to call for health check
        
        Returns:
            True if health check passes, False otherwise
        """
        if self.state != CircuitState.OPEN:
            return True
        
        try:
            await check_fn()
            # If health check passes, move to half-open
            logger.info(f"Circuit breaker '{self.name}' health check passed - moving to HALF_OPEN")
            self.state = CircuitState.HALF_OPEN
            self.success_count = 1
            self.last_failure_time = None
            return True
        except Exception as e:
            logger.debug(f"Circuit breaker '{self.name}' health check failed: {e}")
            return False


def circuit_breaker(
    failure_threshold: int = 5,
    recovery_timeout: int = 60,
    expected_exception: type = Exception,
    name: Optional[str] = None
):
    """
    Decorator for circuit breaker pattern
    
    Usage:
        @circuit_breaker(failure_threshold=3, recovery_timeout=60)
        async def my_function():
            ...
    """
    def decorator(func):
        cb_name = name or f"{func.__module__}.{func.__name__}"
        breaker = CircuitBreaker(
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
            expected_exception=expected_exception,
            name=cb_name
        )
        
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            return await breaker.call_async(func, *args, **kwargs)
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            return breaker.call(func, *args, **kwargs)
        
        if hasattr(func, '__code__') and func.__code__.co_flags & 0x80:  # CO_COROUTINE
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator

