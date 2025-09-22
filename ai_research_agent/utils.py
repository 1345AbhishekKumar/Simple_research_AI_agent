#!/usr/bin/env python3
import re
import asyncio
from typing import List, Dict, Any, Callable, Awaitable
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def is_url(text: str) -> bool:
    """
    Check if a string is a valid URL.
    
    Args:
        text: String to check
        
    Returns:
        True if the string is a URL, False otherwise
    """
    # Simple URL validation pattern
    url_pattern = re.compile(
        r'^(https?://)'  # http:// or https://
        r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|'  # domain
        r'localhost|'  # localhost
        r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # or IP
        r'(?::\d+)?'  # optional port
        r'(?:/?|[/?]\S+)$', re.IGNORECASE)
    
    return bool(url_pattern.match(text))

async def batch_process(items: List[Any], process_func: Callable[[List[Any]], Awaitable[List[Any]]], 
                        batch_size: int = 10) -> List[List[Any]]:
    """
    Process a list of items in batches.
    
    Args:
        items: List of items to process
        process_func: Async function that processes a batch of items
        batch_size: Size of each batch
        
    Returns:
        List of results from each batch
    """
    batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
    results = []
    
    for i, batch in enumerate(batches):
        logger.info(f"Processing batch {i+1}/{len(batches)} ({len(batch)} items)")
        batch_result = await process_func(batch)
        results.append(batch_result)
        
        # Brief pause between batches to avoid overloading servers
        if i < len(batches) - 1:
            await asyncio.sleep(1)
    
    return results

def clean_text(text: str) -> str:
    """
    Clean text by removing excessive whitespace and normalizing line breaks.
    
    Args:
        text: Text to clean
        
    Returns:
        Cleaned text
    """
    # Replace multiple newlines with a single newline
    text = re.sub(r'\n+', '\n', text)
    
    # Replace multiple spaces with a single space
    text = re.sub(r' +', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text
