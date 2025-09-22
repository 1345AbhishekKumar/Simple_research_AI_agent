#!/usr/bin/env python3
"""
Error Handling Module for Deep Research AI Agent

This module provides a comprehensive error handling system for the Deep Research AI Agent.
It defines custom exception classes, error logging, and recovery strategies.
"""

import logging
import traceback
import sys
import time
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Union
from functools import wraps
import asyncio
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('deep_research_agent.log')
    ]
)
logger = logging.getLogger("deep_research_error_handler")

class ErrorSeverity(Enum):
    """Enumeration for error severity levels"""
    CRITICAL = 0  # Application cannot continue
    HIGH = 1      # Operation failed completely
    MEDIUM = 2    # Operation partially failed but can continue
    LOW = 3       # Minor issue, can be ignored
    INFO = 4      # Informational only

class ErrorCategory(Enum):
    """Enumeration for error categories"""
    NETWORK = "network"
    API = "api"
    PARSING = "parsing"
    CONTENT = "content"
    AUTHENTICATION = "authentication"
    RATE_LIMIT = "rate_limit"
    VALIDATION = "validation"
    SYSTEM = "system"
    UNKNOWN = "unknown"

class DeepResearchError(Exception):
    """Base exception class for Deep Research AI Agent"""
    
    def __init__(
        self, 
        message: str, 
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        category: ErrorCategory = ErrorCategory.UNKNOWN,
        source: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        original_exception: Optional[Exception] = None
    ):
        self.message = message
        self.severity = severity
        self.category = category
        self.source = source
        self.details = details or {}
        self.original_exception = original_exception
        self.timestamp = time.time()
        
        # Log the error
        self._log_error()
        
        super().__init__(self.message)
    
    def _log_error(self) -> None:
        """Log the error with appropriate severity level"""
        log_message = f"[{self.category.value}] {self.message}"
        if self.source:
            log_message += f" (Source: {self.source})"
        
        if self.details:
            log_message += f"\nDetails: {self.details}"
        
        if self.original_exception:
            log_message += f"\nOriginal exception: {str(self.original_exception)}"
            log_message += f"\n{traceback.format_exc()}"
        
        if self.severity == ErrorSeverity.CRITICAL:
            logger.critical(log_message)
        elif self.severity == ErrorSeverity.HIGH:
            logger.error(log_message)
        elif self.severity == ErrorSeverity.MEDIUM:
            logger.warning(log_message)
        elif self.severity == ErrorSeverity.LOW:
            logger.info(log_message)
        else:
            logger.debug(log_message)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the error to a dictionary representation"""
        return {
            "message": self.message,
            "severity": self.severity.name,
            "category": self.category.value,
            "source": self.source,
            "details": self.details,
            "timestamp": self.timestamp
        }
    
    def is_recoverable(self) -> bool:
        """Check if the error is recoverable"""
        return self.severity != ErrorSeverity.CRITICAL

# Specific exception classes
class NetworkError(DeepResearchError):
    """Exception raised for network-related errors"""
    
    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("category", ErrorCategory.NETWORK)
        super().__init__(message, **kwargs)

class APIError(DeepResearchError):
    """Exception raised for API-related errors"""
    
    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("category", ErrorCategory.API)
        super().__init__(message, **kwargs)

class RateLimitError(APIError):
    """Exception raised when hitting API rate limits"""
    
    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("category", ErrorCategory.RATE_LIMIT)
        super().__init__(message, **kwargs)

class ContentError(DeepResearchError):
    """Exception raised for content-related errors"""
    
    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("category", ErrorCategory.CONTENT)
        super().__init__(message, **kwargs)

class ValidationError(DeepResearchError):
    """Exception raised for validation errors"""
    
    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("category", ErrorCategory.VALIDATION)
        super().__init__(message, **kwargs)

class AuthenticationError(DeepResearchError):
    """Exception raised for authentication errors"""
    
    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("category", ErrorCategory.AUTHENTICATION)
        kwargs.setdefault("severity", ErrorSeverity.HIGH)
        super().__init__(message, **kwargs)

class ParsingError(DeepResearchError):
    """Exception raised for parsing errors"""
    
    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("category", ErrorCategory.PARSING)
        super().__init__(message, **kwargs)

class SystemError(DeepResearchError):
    """Exception raised for system-related errors"""
    
    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("category", ErrorCategory.SYSTEM)
        kwargs.setdefault("severity", ErrorSeverity.HIGH)
        super().__init__(message, **kwargs)

# Retry decorators for different error types
def retry_on_network_error(max_attempts: int = 3, min_wait: int = 1, max_wait: int = 10):
    """Decorator to retry a function on network errors"""
    def decorator(func):
        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
            retry=retry_if_exception_type(NetworkError),
            reraise=True
        )
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except NetworkError as e:
                logger.warning(f"Network error, retrying... ({e.message})")
                raise
        return wrapper
    return decorator

def retry_on_api_error(max_attempts: int = 3, min_wait: int = 2, max_wait: int = 30):
    """Decorator to retry a function on API errors"""
    def decorator(func):
        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
            retry=retry_if_exception_type((APIError, RateLimitError)),
            reraise=True
        )
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except (APIError, RateLimitError) as e:
                logger.warning(f"API error, retrying... ({e.message})")
                raise
        return wrapper
    return decorator

# Async versions of retry decorators
def async_retry_on_network_error(max_attempts: int = 3, min_wait: int = 1, max_wait: int = 10):
    """Decorator to retry an async function on network errors"""
    def decorator(func):
        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
            retry=retry_if_exception_type(NetworkError),
            reraise=True
        )
        @wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except NetworkError as e:
                logger.warning(f"Network error in async function, retrying... ({e.message})")
                raise
        return wrapper
    return decorator

def async_retry_on_api_error(max_attempts: int = 3, min_wait: int = 2, max_wait: int = 30):
    """Decorator to retry an async function on API errors"""
    def decorator(func):
        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
            retry=retry_if_exception_type((APIError, RateLimitError)),
            reraise=True
        )
        @wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except (APIError, RateLimitError) as e:
                logger.warning(f"API error in async function, retrying... ({e.message})")
                raise
        return wrapper
    return decorator

# Error handling context manager
class ErrorHandler:
    """Context manager for handling exceptions"""
    
    def __init__(
        self, 
        default_value: Any = None, 
        reraise: bool = False,
        error_callback: Optional[Callable[[Exception], None]] = None
    ):
        self.default_value = default_value
        self.reraise = reraise
        self.error_callback = error_callback
        self.exception = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self.exception = exc_val
            
            # Convert to DeepResearchError if not already
            if not isinstance(exc_val, DeepResearchError):
                if isinstance(exc_val, ConnectionError):
                    self.exception = NetworkError(
                        f"Connection error: {str(exc_val)}",
                        original_exception=exc_val
                    )
                elif isinstance(exc_val, TimeoutError):
                    self.exception = NetworkError(
                        f"Timeout error: {str(exc_val)}",
                        original_exception=exc_val
                    )
                else:
                    self.exception = DeepResearchError(
                        f"Unexpected error: {str(exc_val)}",
                        original_exception=exc_val
                    )
            
            # Call error callback if provided
            if self.error_callback:
                self.error_callback(self.exception)
            
            # Return True to suppress the exception
            return not self.reraise
        
        return True

# Async error handling context manager
class AsyncErrorHandler:
    """Async context manager for handling exceptions"""
    
    def __init__(
        self, 
        default_value: Any = None, 
        reraise: bool = False,
        error_callback: Optional[Callable[[Exception], None]] = None
    ):
        self.default_value = default_value
        self.reraise = reraise
        self.error_callback = error_callback
        self.exception = None
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self.exception = exc_val
            
            # Convert to DeepResearchError if not already
            if not isinstance(exc_val, DeepResearchError):
                if isinstance(exc_val, ConnectionError):
                    self.exception = NetworkError(
                        f"Connection error: {str(exc_val)}",
                        original_exception=exc_val
                    )
                elif isinstance(exc_val, TimeoutError):
                    self.exception = NetworkError(
                        f"Timeout error: {str(exc_val)}",
                        original_exception=exc_val
                    )
                else:
                    self.exception = DeepResearchError(
                        f"Unexpected error: {str(exc_val)}",
                        original_exception=exc_val
                    )
            
            # Call error callback if provided
            if self.error_callback:
                if asyncio.iscoroutinefunction(self.error_callback):
                    await self.error_callback(self.exception)
                else:
                    self.error_callback(self.exception)
            
            # Return True to suppress the exception
            return not self.reraise
        
        return True
