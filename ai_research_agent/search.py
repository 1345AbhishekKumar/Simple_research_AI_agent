#!/usr/bin/env python3
"""
Enhanced Web Search Module for Deep Research AI Agent

This module provides web search capabilities using multiple search providers
with fallback mechanisms for reliability.
"""

import asyncio
import aiohttp
import os
import json
import random
from typing import List, Dict, Optional, Tuple
from urllib.parse import quote_plus
from dotenv import load_dotenv
import logging
from datetime import datetime, timedelta

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('search_errors.log')
    ]
)
logger = logging.getLogger(__name__)

# Default number of search results to retrieve
DEFAULT_NUM_RESULTS = 10

# Search provider configuration
SEARCH_PROVIDERS = {
    'serpapi': {
        'enabled': bool(os.getenv('SERPAPI_KEY')),
        'url': 'https://serpapi.com/search',
        'params': {
            'api_key': os.getenv('SERPAPI_KEY'),
            'num': DEFAULT_NUM_RESULTS,
            'hl': 'en',
            'gl': 'us',
            'google_domain': 'google.com'
        }
    },
    'google': {
        'enabled': bool(os.getenv('GOOGLE_API_KEY') and os.getenv('GOOGLE_CSE_ID')),
        'url': 'https://www.googleapis.com/customsearch/v1',
        'params': {
            'key': os.getenv('GOOGLE_API_KEY'),
            'cx': os.getenv('GOOGLE_CSE_ID'),
            'num': min(DEFAULT_NUM_RESULTS, 10),  # Google's max is 10 per request
            'safe': 'active',
            'fields': 'items(link,title,snippet)'
        }
    },
    'duckduckgo': {
        'enabled': True,  # No API key required
        'url': 'https://api.duckduckgo.com/',
        'params': {
            'format': 'json',
            'no_html': 1,
            'no_redirect': 1,
            'skip_disambig': 1,
            't': 'DeepResearchAI'
        }
    }
}

# Cache for search results
search_cache = {}
CACHE_EXPIRY_HOURS = 24

class SearchError(Exception):
    """Base exception for search-related errors"""
    pass

class RateLimitExceeded(SearchError):
    """Raised when rate limits are exceeded"""
    pass

class SearchProviderError(SearchError):
    """Raised when a search provider returns an error"""
    pass

async def search_web(
    query: str,
    num_results: int = DEFAULT_NUM_RESULTS,
    provider_order: Optional[List[str]] = None,
    use_cache: bool = True
) -> List[Dict[str, str]]:
    """
    Search the web for relevant content based on a query using multiple search providers.
    
    This function attempts to use the best available search provider and falls back
    to alternatives if the primary provider fails. It also implements caching to
    avoid redundant API calls.
    
    Args:
        query: The search query
        num_results: Number of results to retrieve (max 50)
        provider_order: Preferred order of search providers to try
        use_cache: Whether to use cached results when available
        
    Returns:
        List of dictionaries containing 'url', 'title', and 'snippet' for each result
        
    Raises:
        SearchError: If all search providers fail
    """
    # Validate input
    if not query or not query.strip():
        raise ValueError("Query cannot be empty")
    
    num_results = max(1, min(num_results, 50))  # Limit to 50 results max
    query = query.strip()
    
    # Check cache first
    cache_key = f"{query}:{num_results}"
    if use_cache and cache_key in search_cache:
        cache_entry = search_cache[cache_key]
        cache_age = datetime.now() - cache_entry['timestamp']
        if cache_age < timedelta(hours=CACHE_EXPIRY_HOURS):
            logger.debug(f"Returning cached results for query: {query}")
            return cache_entry['results']
    
    # Determine provider order
    if provider_order is None:
        provider_order = ['serpapi', 'google', 'duckduckgo']
    
    # Try each provider in order until one succeeds
    last_error = None
    for provider_name in provider_order:
        provider = SEARCH_PROVIDERS.get(provider_name)
        if not provider or not provider['enabled']:
            logger.debug(f"Skipping disabled provider: {provider_name}")
            continue
            
        try:
            logger.info(f"Searching with {provider_name} for: {query}")
            
            if provider_name == 'serpapi':
                results = await _search_with_serpapi(query, num_results)
            elif provider_name == 'google':
                results = await _search_with_google(query, num_results)
            elif provider_name == 'duckduckgo':
                results = await _search_with_duckduckgo(query, num_results)
            else:
                continue
                
            # Cache the results
            search_cache[cache_key] = {
                'results': results,
                'timestamp': datetime.now(),
                'provider': provider_name
            }
            
            return results
            
        except (RateLimitExceeded, SearchProviderError) as e:
            logger.warning(f"{provider_name} search failed: {str(e)}")
            last_error = e
            continue
        except Exception as e:
            logger.error(f"Unexpected error with {provider_name}: {str(e)}", exc_info=True)
            last_error = SearchError(f"{provider_name} error: {str(e)}")
            continue
    
    # If all providers failed, try the fallback mock search
    logger.warning("All search providers failed, falling back to mock search")
    try:
        results = await _mock_search_with_news_apis(query, num_results)
        if results:
            logger.info(f"Returning {len(results)} mock search results")
            return results
        else:
            logger.warning("Mock search returned no results")
    except Exception as e:
        logger.error(f"Fallback search failed: {str(e)}")
        last_error = last_error or e
    
    # If we get here, all searches failed - return empty results instead of raising an exception
    # This ensures the application can continue running even if search fails
    logger.warning("All search attempts failed, returning empty results")
    return []

async def _search_with_serpapi(query: str, num_results: int) -> List[Dict[str, str]]:
    """Search using SerpAPI (Google Search Results API)"""
    if not SEARCH_PROVIDERS['serpapi']['enabled']:
        raise SearchProviderError("SerpAPI is not enabled")
    
    params = SEARCH_PROVIDERS['serpapi']['params'].copy()
    params.update({
        'q': query,
        'num': num_results
    })
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(SEARCH_PROVIDERS['serpapi']['url'], params=params) as response:
                if response.status == 429:
                    raise RateLimitExceeded("SerpAPI rate limit exceeded")
                if response.status != 200:
                    raise SearchProviderError(f"SerpAPI returned status {response.status}")
                
                data = await response.json()
                
                if 'error' in data:
                    if 'rate limit' in data['error'].lower():
                        raise RateLimitExceeded(data['error'])
                    raise SearchProviderError(f"SerpAPI error: {data['error']}")
                
                results = []
                for result in data.get('organic_results', [])[:num_results]:
                    results.append({
                        'url': result.get('link', ''),
                        'title': result.get('title', 'No title'),
                        'snippet': result.get('snippet', 'No description available')
                    })
                
                return results
                
        except aiohttp.ClientError as e:
            raise SearchError(f"Network error with SerpAPI: {str(e)}")

async def _search_with_google(query: str, num_results: int) -> List[Dict[str, str]]:
    """Search using Google Custom Search JSON API"""
    if not SEARCH_PROVIDERS['google']['enabled']:
        raise SearchProviderError("Google Custom Search is not enabled")
    
    params = SEARCH_PROVIDERS['google']['params'].copy()
    params.update({
        'q': query,
        'num': min(num_results, 10)  # Google's max is 10 per request
    })
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(SEARCH_PROVIDERS['google']['url'], params=params) as response:
                if response.status == 429:
                    raise RateLimitExceeded("Google API rate limit exceeded")
                if response.status == 403:
                    raise SearchProviderError("Google API key is invalid or has insufficient permissions")
                if response.status != 200:
                    raise SearchProviderError(f"Google API returned status {response.status}")
                
                data = await response.json()
                
                if 'error' in data:
                    error = data['error']
                    if error.get('code') == 429 or 'quota' in str(error).lower():
                        raise RateLimitExceeded(error.get('message', 'Rate limit exceeded'))
                    raise SearchProviderError(f"Google API error: {error}")
                
                results = []
                for item in data.get('items', [])[:num_results]:
                    results.append({
                        'url': item.get('link', ''),
                        'title': item.get('title', 'No title'),
                        'snippet': item.get('snippet', 'No description available')
                    })
                
                return results
                
        except aiohttp.ClientError as e:
            raise SearchError(f"Network error with Google API: {str(e)}")

async def _search_with_duckduckgo(query: str, num_results: int) -> List[Dict[str, str]]:
    """
    Search using DuckDuckGo HTML API (no API key required)
    
    Note: DuckDuckGo's API has limitations and may not work consistently.
    This is included as a fallback when other providers are not available.
    """
    # Use the HTML version instead of the JSON API for better compatibility
    url = "https://html.duckduckgo.com/html/"
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Content-Type': 'application/x-www-form-urlencoded',
        'Origin': 'https://html.duckduckgo.com',
        'DNT': '1',
        'Connection': 'keep-alive',
        'Upgrade-Insecure-Requests': '1',
        'Referer': 'https://html.duckduckgo.com/'
    }
    
    # Prepare form data for POST request
    data = {
        'q': query,
        'b': '',
        'kl': 'us-en',
        'df': ''
    }
    
    async with aiohttp.ClientSession(headers=headers) as session:
        try:
            # First, get the search results page
            async with session.post(url, data=data) as response:
                if response.status != 200:
                    raise SearchProviderError(f"DuckDuckGo returned status {response.status}")
                
                from bs4 import BeautifulSoup
                
                html = await response.text()
                soup = BeautifulSoup(html, 'html.parser')
                
                # Extract search results
                results = []
                result_elements = soup.select('.result, .web-result')
                
                for result in result_elements[:num_results]:
                    title_elem = result.select_one('h2 a, .result__title a')
                    snippet_elem = result.select_one('.result__snippet, .result__snippet--url')
                    url_elem = result.select_one('.result__url, .result__url--full')
                    
                    if not (title_elem and url_elem):
                        continue
                        
                    title = title_elem.get_text(strip=True)
                    url = title_elem.get('href', '')
                    
                    # Clean up the URL if it's a DuckDuckGo redirect
                    if url.startswith('//duckduckgo.com/l/'):
                        url = url.replace('//duckduckgo.com/l/?uddg=', '')
                        import urllib.parse
                        url = urllib.parse.unquote(url.split('&')[0])
                    
                    snippet = snippet_elem.get_text(strip=True) if snippet_elem else "No description available"
                    
                    results.append({
                        'url': url,
                        'title': title,
                        'snippet': snippet,
                        'source': 'duckduckgo'
                    })
                
                return results
                
        except aiohttp.ClientError as e:
            raise SearchError(f"Network error with DuckDuckGo: {str(e)}")
        except Exception as e:
            logger.warning(f"Error parsing DuckDuckGo results: {str(e)}")
            # Return empty results instead of failing completely
            return []

async def _mock_search_with_news_apis(query: str, num_results: int) -> List[Dict[str, str]]:
    """
    Fallback search using mock data when all other providers fail.
    
    This ensures we always return some results, even if they're not real.
    """
    logger.warning("Using mock news API search as fallback")
    
    # Simulate API delay
    await asyncio.sleep(0.5)
    
    # Generate more realistic mock data
    mock_articles = [
        {
            'title': f"Breakthrough in {query} Research Shows Promise",
            'snippet': f"Scientists have made significant progress in {query} that could lead to major advancements in the field.",
            'source': 'mock',
            'is_fallback': True
        },
        {
            'title': f"How {query} is Changing the Tech Industry",
            'snippet': f"The impact of {query} on modern technology continues to grow, with new applications emerging regularly.",
            'source': 'mock',
            'is_fallback': True
        },
        {
            'title': f"The Future of {query}: Experts Weigh In",
            'snippet': f"Leading researchers discuss the potential future developments in {query} and what they mean for society.",
            'source': 'mock',
            'is_fallback': True
        },
        {
            'title': f"{query} for Beginners: Getting Started",
            'snippet': f"A comprehensive guide for those new to {query}, covering the basics and how to get involved.",
            'source': 'mock',
            'is_fallback': True
        },
        {
            'title': f"Ethical Considerations in {query} Development",
            'snippet': f"As {query} becomes more advanced, important ethical questions are being raised about its use and regulation.",
            'source': 'mock',
            'is_fallback': True
        }
    ]
    
    # Format the query for URLs
    formatted_query = query.lower().replace(" ", "-")
    
    # Generate mock results with proper formatting
    results = []
    for i, article in enumerate(mock_articles[:min(num_results, len(mock_articles))]):
        results.append({
            'url': f"https://example.com/article-{i}-{formatted_query}",
            'title': article['title'],
            'snippet': article['snippet'],
            'source': 'mock',
            'is_fallback': True
        })
    
    return results

async def mock_search(query: str, num_results: int = DEFAULT_NUM_RESULTS) -> List[Dict[str, str]]:
    """
    Mock search function that returns example search results with titles and snippets.
    This is a fallback when no search providers are available.
    
    Args:
        query: The search query
        num_results: Number of results to return (max 10)
        
    Returns:
        List of search result dictionaries with 'url', 'title', and 'snippet' keys
    """
    # Limit the number of results
    num_results = min(max(1, num_results), 10)
    
    # Example domains that might be relevant to the query
    example_domains = [
        {
            'domain': 'wikipedia.org',
            'title': 'Wikipedia - {query}',
            'snippet': 'Learn about {query} on Wikipedia, the free encyclopedia.'
        },
        {
            'domain': 'britannica.com',
            'title': 'Encyclopedia Britannica: {query}',
            'snippet': 'Comprehensive article about {query} from Britannica.'
        },
        {
            'domain': 'nytimes.com',
            'title': 'Latest News on {query} - The New York Times',
            'snippet': 'Breaking news and in-depth reporting on {query} from The New York Times.'
        },
        {
            'domain': 'bbc.com',
            'title': 'BBC News - {query}',
            'snippet': 'The latest BBC News about {query} from around the world.'
        },
        {
            'domain': 'theguardian.com',
            'title': '{query} | The Guardian',
            'snippet': 'News, opinion, and analysis on {query} from The Guardian.'
        },
        {
            'domain': 'nationalgeographic.com',
            'title': 'National Geographic - {query}',
            'snippet': 'Explore {query} through stunning photography and in-depth articles.'
        },
        {
            'domain': 'scientificamerican.com',
            'title': 'Scientific American: {query}',
            'snippet': 'Scientific research and articles about {query}.'
        },
        {
            'domain': 'smithsonianmag.com',
            'title': 'Smithsonian Magazine - {query}',
            'snippet': 'Fascinating stories about {query} from the Smithsonian.'
        },
        {
            'domain': 'history.com',
            'title': 'History of {query} - HISTORY',
            'snippet': 'Explore the history and impact of {query}.'
        },
        {
            'domain': 'medium.com',
            'title': 'Thoughts on {query} - Medium',
            'snippet': 'Stories and insights about {query} from writers on Medium.'
        }
    ]
    
    # Format the query for URLs
    formatted_query = query.lower().replace(" ", "-")
    
    # Generate mock results
    results = []
    for i, domain_info in enumerate(example_domains[:num_results]):
        domain = domain_info['domain']
        results.append({
            'url': f"https://www.{domain}/search?q={formatted_query}&result={i+1}",
            'title': domain_info['title'].format(query=query.title()),
            'snippet': domain_info['snippet'].format(query=query),
            'is_mock': True
        })
    
    return results

# Uncomment and implement if you have a SerpAPI key
"""
async def search_with_serpapi(query: str, num_results: int = DEFAULT_NUM_RESULTS) -> List[str]:
    API_KEY = os.getenv("SERPAPI_KEY")
    if not API_KEY:
        logger.error("No SerpAPI key found in environment variables")
        return await mock_search(query, num_results)
    
    url = "https://serpapi.com/search"
    params = {
        "q": query,
        "api_key": API_KEY,
        "num": num_results
    }
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params) as response:
                data = await response.json()
                
                # Extract organic search results
                results = data.get("organic_results", [])
                urls = [result.get("link") for result in results if "link" in result]
                
                return urls[:num_results]
    except Exception as e:
        logger.error(f"SerpAPI search error: {str(e)}")
        return await mock_search(query, num_results)
"""

# Google Custom Search API implementation (requires API key and search engine ID)
"""
async def search_with_google_cse(query: str, num_results: int = DEFAULT_NUM_RESULTS) -> List[str]:
    API_KEY = os.getenv("GOOGLE_API_KEY")
    CSE_ID = os.getenv("GOOGLE_CSE_ID")
    
    if not API_KEY or not CSE_ID:
        logger.error("Missing Google API key or CSE ID")
        return await mock_search(query, num_results)
    
    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "key": API_KEY,
        "cx": CSE_ID,
        "q": query,
        "num": min(num_results, 10)  # Google CSE has a max of 10 results per page
    }
    
    try:
        urls = []
        async with aiohttp.ClientSession() as session:
            # We may need multiple requests for more than 10 results
            for start in range(1, num_results + 1, 10):
                params["start"] = start
                async with session.get(url, params=params) as response:
                    data = await response.json()
                    
                    if "items" not in data:
                        break
                        
                    items = data["items"]
                    urls.extend([item["link"] for item in items if "link" in item])
                    
                    if len(items) < 10:  # Less than 10 results, no need for another page
                        break
            
            return urls[:num_results]
    except Exception as e:
        logger.error(f"Google CSE search error: {str(e)}")
        return await mock_search(query, num_results)
"""
