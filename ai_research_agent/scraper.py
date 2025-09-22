#!/usr/bin/env python3
import asyncio
import aiohttp
import random
import time
from bs4 import BeautifulSoup
import html2text
from typing import Dict, List, Tuple, Optional, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# HTML to text converter
text_maker = html2text.HTML2Text()
text_maker.ignore_links = False
text_maker.ignore_images = True
text_maker.ignore_tables = False
text_maker.ignore_emphasis = True
text_maker.body_width = 0  # No wrapping

# List of realistic user agents to rotate
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:120.0) Gecko/20100101 Firefox/120.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.1 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36 Edg/119.0.0.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
]

def get_random_user_agent() -> str:
    """Return a random user agent from the list."""
    return random.choice(USER_AGENTS)

async def fetch_url(session: aiohttp.ClientSession, url: str, max_retries: int = 3) -> Tuple[str, Dict]:
    """
    Fetch content from a URL using aiohttp with retry logic.
    
    Args:
        session: aiohttp ClientSession
        url: URL to fetch
        max_retries: Maximum number of retry attempts
        
    Returns:
        Tuple of (url, content_dict)
    """
    headers = {
        "User-Agent": get_random_user_agent(),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1"
    }
    
    last_error = None
    
    for attempt in range(max_retries):
        try:
            # Add a small delay between retries
            if attempt > 0:
                await asyncio.sleep(2 ** attempt)  # Exponential backoff
                
            logger.info(f"Attempt {attempt + 1}/{max_retries} - Fetching {url}")
            
            # Rotate user agent for each attempt
            headers["User-Agent"] = get_random_user_agent()
            
            # Add cache-busting parameter
            cache_buster = f"_t={int(time.time())}"
            separator = '&' if '?' in url else '?'
            final_url = f"{url}{separator}{cache_buster}" if 't=' not in url else url
            
            async with session.get(final_url, headers=headers, timeout=30, 
                                 allow_redirects=True, ssl=False) as response:
                if response.status == 403:
                    logger.warning(f"Access forbidden (403) for {url} - attempt {attempt + 1}")
                    last_error = f"HTTP 403 Forbidden - Access denied"
                    continue
                    
                if response.status == 429:
                    retry_after = int(response.headers.get('Retry-After', 5))
                    logger.warning(f"Rate limited (429) for {url} - retrying after {retry_after} seconds")
                    await asyncio.sleep(retry_after)
                    continue
                    
                if response.status != 200:
                    logger.warning(f"Failed to fetch {url}: HTTP {response.status}")
                    last_error = f"HTTP Error: {response.status}"
                    continue
                    
                # Check content type to ensure we're getting HTML
                content_type = response.headers.get('Content-Type', '').lower()
                if 'text/html' not in content_type and 'application/xhtml+xml' not in content_type:
                    logger.warning(f"Unexpected content type {content_type} for {url}")
                    last_error = f"Unexpected content type: {content_type}"
                    continue
                    
                html = await response.text(encoding='utf-8', errors='replace')
                
                # Parse HTML with BeautifulSoup
                soup = BeautifulSoup(html, 'lxml')
                
                # Extract title
                title = soup.title.string if soup.title else "No title"
                
                # Remove scripts, styles, and other non-content elements
                for element in soup(["script", "style", "nav", "footer", "header", "aside", "iframe", "noscript"]):
                    element.decompose()
                
                # Try to find the main content
                main_content = None
                
                # Look for common content containers
                content_candidates = soup.select("article, main, #content, .content, .post, .entry, .post-content, [role='main']")
                
                if content_candidates:
                    # Use the largest content block by text length
                    main_content = max(content_candidates, key=lambda x: len(x.get_text()))
                else:
                    # Fallback to body if no main content container found
                    main_content = soup.body
                
                if not main_content:
                    # Ultimate fallback if everything else fails
                    main_content = soup
                
                # Convert HTML to markdown-formatted text
                clean_text = text_maker.handle(str(main_content))
                
                return url, {
                    "title": title,
                    "text": clean_text,
                    "html": str(main_content),
                    "url": url,
                    "status": "success"
                }
        except asyncio.TimeoutError:
            last_error = "Request timed out"
            logger.warning(f"Timeout while fetching {url}")
            continue
        except aiohttp.ClientError as e:
            last_error = f"Network error: {str(e)}"
            logger.error(f"Network error while fetching {url}: {str(e)}")
            continue
        except Exception as e:
            last_error = f"Unexpected error: {str(e)}"
            logger.error(f"Error processing {url}: {str(e)}", exc_info=True)
            continue
    
    # If we get here, all retries have failed
    return url, {
        "error": last_error or "Unknown error occurred",
        "status": "failed"
    }

async def scrape_urls(urls: List[str], max_concurrent: int = 5) -> Dict:
    """
    Scrape multiple URLs with rate limiting and concurrency control.
    
    Args:
        urls: List of URLs to scrape
        max_concurrent: Maximum number of concurrent requests
        
    Returns:
        Dictionary mapping URLs to their content
    """
    results = {}
    connector = aiohttp.TCPConnector(limit=max_concurrent, ssl=False)
    timeout = aiohttp.ClientTimeout(total=60, connect=30, sock_connect=30, sock_read=30)
    
    async with aiohttp.ClientSession(
        connector=connector,
        timeout=timeout,
        headers={"Connection": "keep-alive"}
    ) as session:
        # Process URLs in batches to avoid overwhelming servers
        batch_size = max_concurrent
        for i in range(0, len(urls), batch_size):
            batch = urls[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(len(urls)-1)//batch_size + 1}")
            
            tasks = [fetch_url(session, url) for url in batch]
            responses = await asyncio.gather(*tasks, return_exceptions=True)
            
            for response in responses:
                if isinstance(response, Exception):
                    logger.error(f"Task failed: {str(response)}")
                    continue
                    
                url, content = response
                results[url] = content
                
                # Small delay between batches
                await asyncio.sleep(1)
    
    return results
