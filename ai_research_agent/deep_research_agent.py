#!/usr/bin/env python3
"""
Deep Research AI Agent

This agent provides comprehensive, multi-source, high-quality research on any given topic.
It combines web scraping, content analysis, and advanced AI capabilities to generate
detailed research reports with proper citations and validation.

Features:
- Process natural language topics or direct URLs
- Perform web searches to find authoritative sources
- Extract and clean content from web pages
- Cross-validate information across multiple sources
- Generate structured research reports
- Support for follow-up interactions
"""

import asyncio
import json
import os
import re
import time
import logging
from typing import List, Dict, Any, Optional, Union
import nest_asyncio

from scraper import scrape_urls
from search import search_web
from utils import is_url, batch_process, clean_text
from memory import Memory
from ai_models import AIModels

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Apply nest_asyncio to allow nested event loops (useful in notebooks or interactive environments)
nest_asyncio.apply()

class DeepResearchAgent:
    """Advanced AI agent for comprehensive research across multiple sources"""
    
    def __init__(self):
        """Initialize the Deep Research Agent"""
        self.memory = Memory()
        self.ai_models = AIModels()
        self.report_cache = {}  # Cache for storing generated reports
        
    async def process_input(self, user_input: str, min_sources: int = 10) -> Dict:
        """
        Process user input (research topic or URLs) and return a comprehensive report.
        
        Args:
            user_input: Either a research topic or comma-separated URLs
            min_sources: Minimum number of sources to retrieve if input is a topic
        
        Returns:
            Dictionary containing the research report and metadata
        """
        start_time = time.time()
        logger.info(f"Starting research process for: {user_input[:100]}...")
        
        # Check if input contains URLs
        if "," in user_input or is_url(user_input):
            # Split by comma and strip whitespace
            urls = [url.strip() for url in user_input.split(",")]
            # Filter out non-URLs
            urls = [url for url in urls if is_url(url)]
            logger.info(f"Processing {len(urls)} URLs directly provided by user")
            topic = "URL Analysis" # Default topic for URL inputs
        else:
            # Input is a research topic, perform web search
            topic = user_input
            logger.info(f"Searching web for topic: {topic}")
            urls = await search_web(topic, num_results=min_sources)
            logger.info(f"Found {len(urls)} relevant URLs for research")
        
        if not urls:
            return {
                "research_topic": topic,
                "error": "No valid URLs found to process. Please provide a different topic or valid URLs.",
                "timestamp": time.time(),
                "processing_time": time.time() - start_time
            }
        
        # Process URLs and extract content
        logger.info("Extracting content from sources...")
        scraped_contents = await self._process_sources(urls)
        
        # Summarize content from each source
        logger.info("Summarizing content from each source...")
        summaries = await self._summarize_sources(scraped_contents)
        
        # Extract common themes
        logger.info("Identifying key themes across sources...")
        themes = await self.ai_models.analyze_themes(summaries)
        
        # Cross-validate information for each theme
        logger.info("Cross-validating information across sources...")
        validations = {}
        for theme in themes:
            theme_name = theme.split(':')[0].strip() if ':' in theme else theme
            logger.info(f"Analyzing theme: {theme_name}")
            validation = await self.ai_models.cross_validate(summaries, theme)
            validations[theme_name] = validation
        
        # Generate the comprehensive research report
        logger.info("Generating comprehensive research report...")
        report = await self.ai_models.generate_research_report(topic, summaries, themes, validations)
        
        # Prepare the result
        result = {
            "research_topic": topic,
            "report": report,
            "sources": [{
                "url": summary.get("source", {}).get("url", ""),
                "title": summary.get("source", {}).get("title", ""),
                "summary": summary.get("summary", ""),
                "key_points": summary.get("key_points", [])
            } for summary in summaries],
            "themes": themes,
            "timestamp": time.time(),
            "processing_time": time.time() - start_time
        }
        
        # Save result to memory for follow-up questions
        self.memory.add_interaction(topic, result)
        
        # Cache the report for potential follow-up questions
        self.report_cache[topic] = result
        
        return result
    
    async def _process_sources(self, urls: List[str]) -> Dict:
        """
        Process sources by scraping content from URLs
        
        Args:
            urls: List of URLs to scrape
            
        Returns:
            Dictionary mapping URLs to their content
        """
        # Process URLs in batches if there are many
        if len(urls) > 20:
            logger.info(f"Processing {len(urls)} URLs in batches...")
            batch_results = await batch_process(urls, self._process_url_batch, batch_size=10)
            # Combine results from all batches
            results = {}
            for batch_result in batch_results:
                results.update(batch_result)
            return results
        else:
            return await scrape_urls(urls)
    
    async def _process_url_batch(self, urls: List[str]) -> Dict:
        """Process a batch of URLs"""
        return await scrape_urls(urls)
    
    async def _summarize_sources(self, scraped_contents: Dict) -> List[Dict]:
        """
        Summarize content from each source
        
        Args:
            scraped_contents: Dictionary mapping URLs to their content
            
        Returns:
            List of summary dictionaries
        """
        summaries = []
        summarization_tasks = []
        
        # Create tasks for summarizing each source
        for url, content in scraped_contents.items():
            if "error" in content:
                # Add error info for failed URLs
                summaries.append({
                    "summary": "Failed to process this URL.",
                    "key_points": ["Error occurred during scraping or processing."],
                    "source": {
                        "url": url,
                        "title": "Unknown",
                        "error": content["error"]
                    }
                })
            else:
                # Create a summarization task for valid content
                task = self.ai_models.summarize_content(content["text"], content["title"], url)
                summarization_tasks.append(task)
        
        # Run all summarization tasks concurrently
        if summarization_tasks:
            task_results = await asyncio.gather(*summarization_tasks)
            summaries.extend(task_results)
        
        return summaries
    
    async def process_followup(self, topic: str, query: str) -> Dict:
        """
        Process a follow-up question related to a previous research topic
        
        Args:
            topic: The original research topic
            query: The follow-up question
            
        Returns:
            Dictionary with the response to the follow-up question
        """
        logger.info(f"Processing follow-up question: {query}")
        
        # Check if we have a cached report for this topic
        if topic not in self.report_cache:
            # Check memory for previously researched topics
            memory_data = self.memory.get_memory()
            found = False
            
            for interaction in memory_data.get("interactions", []):
                if interaction.get("query") == topic:
                    # Found the topic in memory
                    self.report_cache[topic] = interaction.get("results")
                    found = True
                    break
            
            if not found:
                logger.warning(f"No previous research found for topic: {topic}")
                return {
                    "topic": topic,
                    "query": query,
                    "error": "No previous research found for this topic. Please conduct a new research query.",
                    "timestamp": time.time()
                }
        
        # Retrieve the cached report
        report_data = self.report_cache[topic]
        
        # Create a prompt for the follow-up question
        followup_prompt = f"""
        You are an expert research assistant. You previously conducted research on the topic:
        "{topic}"
        
        Now you need to answer this follow-up question:
        "{query}"
        
        Use the following research data to provide a detailed answer:
        
        REPORT:
        {report_data.get("report", "No report available.")}
        
        SOURCES:
        {json.dumps(report_data.get("sources", []), indent=2)}
        
        Provide a comprehensive answer that directly addresses the follow-up question.
        Include specific references to sources when appropriate.
        If the question cannot be answered with the available research, clearly state this.
        """
        
        # Use AI models to generate the follow-up response
        try:
            if self.ai_models.claude_available:
                response = await self.ai_models.generate_with_claude(followup_prompt)
            elif self.ai_models.gemini_available:
                response = await self.ai_models.generate_with_gemini(followup_prompt)
            else:
                response = "No AI models available to process follow-up questions."
            
            result = {
                "topic": topic,
                "query": query,
                "response": response,
                "timestamp": time.time()
            }
            
            # Add to memory
            self.memory.add_interaction(f"Follow-up on {topic}: {query}", result)
            
            return result
        except Exception as e:
            logger.error(f"Error processing follow-up question: {str(e)}")
            return {
                "topic": topic,
                "query": query,
                "error": f"Error processing follow-up question: {str(e)}",
                "timestamp": time.time()
            }
    
    def get_memory(self) -> Dict:
        """Return the agent's memory for reference"""
        return self.memory.get_memory()

# Function to use the agent
async def run_deep_research(user_input: str) -> Dict:
    """Run the Deep Research Agent with the given input"""
    agent = DeepResearchAgent()
    results = await agent.process_input(user_input)
    return results

# Function to handle follow-up questions
async def run_followup(topic: str, query: str) -> Dict:
    """Run a follow-up question on a previous research topic"""
    agent = DeepResearchAgent()
    return await agent.process_followup(topic, query)

# For direct script execution
if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Deep Research AI Agent")
    parser.add_argument("input", nargs="?", help="Research topic or comma-separated URLs")
    parser.add_argument("--followup", "-f", help="Follow-up question for a previous topic")
    parser.add_argument("--topic", "-t", help="Previous topic for follow-up question")
    
    args = parser.parse_args()
    
    if args.followup and args.topic:
        # Process a follow-up question
        result = asyncio.run(run_followup(args.topic, args.followup))
        print(result.get("response", "Error: " + result.get("error", "Unknown error")))
    elif args.input:
        # Process a new research query
        result = asyncio.run(run_deep_research(args.input))
        
        # Print the research report
        if "error" in result:
            print(f"Error: {result['error']}")
        else:
            print(result.get("report", "No report generated"))
    else:
        # No arguments provided, prompt for input
        user_input = input("Enter a research topic or comma-separated URLs: ")
        result = asyncio.run(run_deep_research(user_input))
        
        # Print the research report
        if "error" in result:
            print(f"Error: {result['error']}")
        else:
            print(result.get("report", "No report generated"))
