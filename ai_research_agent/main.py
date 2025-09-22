#!/usr/bin/env python3
import asyncio
import re
from typing import List, Dict, Union, Optional
import nest_asyncio

from scraper import scrape_urls
from search import search_web
from summarizer import summarize_content
from memory import Memory
from utils import is_url, batch_process

# Apply nest_asyncio to allow nested event loops (useful in notebooks or interactive environments)
nest_asyncio.apply()

class AIResearchAgent:
    def __init__(self):
        self.memory = Memory()
        
    async def process_input(self, user_input: str) -> List[Dict]:
        """
        Process user input (text prompt or URLs) and return structured summaries.
        
        Args:
            user_input: Either a text prompt or comma-separated URLs
        
        Returns:
            List of dictionaries containing structured summaries
        """
        # Check if input contains URLs
        if "," in user_input or is_url(user_input):
            # Split by comma and strip whitespace
            urls = [url.strip() for url in user_input.split(",")]
            # Filter out non-URLs
            urls = [url for url in urls if is_url(url)]
            print(f"Processing {len(urls)} URLs directly provided by user...")
        else:
            # Input is a text prompt, perform web search
            print(f"Searching web for: {user_input}")
            search_results = await search_web(user_input)
            print(f"Found {len(search_results)} relevant URLs...")
            
            # Extract just the URLs from the search results
            urls = [result['url'] for result in search_results if 'url' in result]
            
            # Store the full search results in memory for reference
            self.memory.add_search_results(user_input, search_results)
        
        if not urls:
            return [{"error": "No valid URLs found to process."}]
        
        # Process URLs in batches if there are many
        if len(urls) > 20:
            print(f"Processing {len(urls)} URLs in batches...")
            results = await batch_process(urls, self.process_url_batch, batch_size=10)
            # Flatten results
            summaries = [summary for batch in results for summary in batch]
        else:
            summaries = await self.process_url_batch(urls)
        
        # Update memory with the processed results
        self.memory.add_interaction(user_input, summaries)
        
        return summaries
    
    async def process_url_batch(self, urls: List[str]) -> List[Dict]:
        """
        Process a batch of URLs.
        
        Args:
            urls: List of URLs to process
            
        Returns:
            List of dictionaries containing summarized content for each URL
        """
        if not urls:
            return []
            
        # Ensure all URLs are strings and valid
        valid_urls = []
        for url in urls:
            if not isinstance(url, str) or not url.startswith(('http://', 'https://')):
                logger.warning(f"Skipping invalid URL: {url}")
                continue
            valid_urls.append(url)
        
        if not valid_urls:
            return [{"error": "No valid URLs provided for processing"}]
        
        # Scrape the URLs
        try:
            scraped_contents = await scrape_urls(valid_urls)
        except Exception as e:
            logger.error(f"Error scraping URLs: {str(e)}")
            return [{"error": f"Error scraping URLs: {str(e)}"}]
        
        # Process the scraped content
        summaries = []
        for url, content in scraped_contents.items():
            if not content:
                summaries.append({
                    "summary": "No content available for this URL.",
                    "key_points": ["The URL could not be processed or returned no content."],
                    "source": {
                        "url": url,
                        "title": "Unknown",
                        "error": "No content available"
                    }
                })
                continue
                
            if "error" in content:
                summaries.append({
                    "summary": "Failed to process this URL.",
                    "key_points": ["An error occurred while processing this URL."],
                    "source": {
                        "url": url,
                        "title": content.get("title", "Unknown"),
                        "error": content["error"]
                    }
                })
                continue
            
            # If we have valid content, summarize it
            try:
                summary = summarize_content(
                    content.get("text", ""),
                    content.get("title", url),
                    url
                )
                summaries.append(summary)
            except Exception as e:
                logger.error(f"Error summarizing content from {url}: {str(e)}")
                summaries.append({
                    "summary": "Error summarizing content.",
                    "key_points": ["An error occurred while summarizing the content."],
                    "source": {
                        "url": url,
                        "title": content.get("title", "Unknown"),
                        "error": str(e)
                    }
                })
        
        return summaries
    
    def get_memory(self) -> Dict:
        """Return the agent's memory for follow-up questions"""
        return self.memory.get_memory()

# Function to use the agent
async def run_agent(user_input: str) -> List[Dict]:
    """Run the AI Research Agent with the given input"""
    agent = AIResearchAgent()
    results = await agent.process_input(user_input)
    return results

# For direct script execution
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Join all arguments to support spaces in the input
        user_input = " ".join(sys.argv[1:])
    else:
        user_input = input("Enter a topic or comma-separated URLs: ")
    
    results = asyncio.run(run_agent(user_input))
    
    # Print results in a structured format
    for i, result in enumerate(results, 1):
        print(f"\n--- Result {i} ---")
        print(f"## Summary")
        print(result.get("summary", "No summary available."))
        
        print(f"\n## Key Points")
        for point in result.get("key_points", ["No key points available."]):
            print(f"- {point}")
        
        print(f"\n## Source")
        source = result.get("source", {})
        print(f"- URL: {source.get('url', 'Unknown')}")
        print(f"- Title: {source.get('title', 'Unknown')}")
        
        if "error" in source:
            print(f"- Error: {source['error']}")
        
        print("-" * 40)
