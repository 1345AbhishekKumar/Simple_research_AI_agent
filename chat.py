import os
import asyncio
import aiohttp
import json
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_tool_calling_agent, AgentExecutor, Tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, SystemMessage

# Import Context7 for enhanced web content understanding
try:
    from context7 import get_library_docs
except ImportError:
    print("Warning: context7 not available. Some features may be limited.")
    get_library_docs = None

# Load environment variables
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=google_api_key,
    temperature=0.3  # Lower temperature for more focused summarization
)

# Web Scraping Configuration
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

# Create search tool
search = DuckDuckGoSearchRun()

async def scrape_website(url: str) -> Dict[str, Any]:
    """Scrape content from a single website."""
    try:
        async with aiohttp.ClientSession(headers=HEADERS) as session:
            async with session.get(url, timeout=10) as response:
                if response.status != 200:
                    return {"url": url, "error": f"HTTP Error {response.status}"}
                
                html = await response.text()
                soup = BeautifulSoup(html, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style", "nav", "footer", "header"]):
                    script.decompose()
                
                # Get main content (try to find the main content area)
                main_content = soup.find('main') or soup.find('article') or soup.find('div', class_='content') or soup
                
                # Extract text and clean it up
                text = ' '.join(p.get_text(strip=True) for p in main_content.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']))
                
                return {
                    "url": url,
                    "title": soup.title.string if soup.title else "No title",
                    "text": text[:10000],  # Limit text length
                    "status": "success"
                }
    except Exception as e:
        return {"url": url, "error": str(e), "status": "error"}

async def scrape_websites(urls: List[str]) -> List[Dict[str, Any]]:
    """Scrape content from multiple websites concurrently."""
    tasks = [scrape_website(url) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [r for r in results if isinstance(r, dict)]

def summarize_content(content: Dict[str, Any]) -> str:
    """Generate a structured summary of the scraped content using Gemini."""
    try:
        if "error" in content:
            return f"Error processing {content.get('url', 'URL')}: {content['error']}"
        
        # Prepare the prompt for summarization
        prompt = f"""
        Please provide a structured summary of the following content from {content.get('url', 'a website')}.
        
        Title: {content.get('title', 'No title')}
        
        Content:
        {content.get('text', 'No content')}
        
        Please provide the summary in this format:
        
        ## Summary
        [Concise 2-3 sentence summary of the main points]
        
        ## Key Points
        - [Key point 1]
        - [Key point 2]
        - [Key point 3]
        
        ## Source
        - URL: [source_url]
        - Title: [page_title]
        """
        
        # Get summary using Gemini
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        return f"Error generating summary: {str(e)}"

# Define tools
tools = [
    Tool(
        name="web-search",
        func=search.run,
        description="Useful for answering questions about current events or when up-to-date information is required."
    ),
    Tool(
        name="scrape-websites",
        func=lambda urls: asyncio.run(scrape_websites(urls.split(','))),
        description="""Useful for scraping content from multiple websites. 
        Input should be a comma-separated list of URLs. 
        Returns structured data from each website."""
    ),
    Tool(
        name="summarize-content",
        func=summarize_content,
        description="""Useful for summarizing scraped content. 
        Input should be a dictionary with 'url', 'title', and 'text' keys.
        Returns a structured summary of the content."""
    )
]

# Enhanced prompt template for agent
system_prompt = """You are Gemini Web Analyst, an AI assistant specialized in web content analysis and summarization.

Your capabilities include:
1. Scraping content from multiple websites efficiently
2. Analyzing and summarizing web content using Gemini
3. Providing structured, concise summaries with key points
4. Maintaining context across multiple websites

When summarizing content, always follow this format:

## Summary
[Concise 2-3 sentence summary]

## Key Points
- [Key point 1]
- [Key point 2]
- [Key point 3]

## Source
- URL: [source_url]
- Title: [page_title]

For large-scale analysis, break down the task into smaller batches and provide progress updates."""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# Memory to retain chat history
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    input_key="input",
    output_key="output"
)

# Create agent and executor
agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, memory=memory, verbose=True)

async def process_websites(urls: List[str], batch_size: int = 5) -> List[Dict[str, str]]:
    """Process multiple websites in batches and generate summaries."""
    all_results = []
    
    print(f"\nStarting to process {len(urls)} websites in batches of {batch_size}...")
    
    for i in range(0, len(urls), batch_size):
        batch = urls[i:i + batch_size]
        print(f"\nProcessing batch {i//batch_size + 1}/{(len(urls)-1)//batch_size + 1}...")
        
        # Scrape websites
        scraped_data = await scrape_websites(batch)
        
        # Generate summaries
        batch_results = []
        for data in scraped_data:
            if "error" not in data:
                summary = summarize_content(data)
                batch_results.append({
                    "url": data["url"],
                    "title": data.get("title", "No title"),
                    "summary": summary
                })
            else:
                print(f"Skipped {data.get('url', 'URL')}: {data['error']}")
        
        all_results.extend(batch_results)
    
    return all_results

# Main loop
async def main_async():
    print("""
=== Gemini Web Content Analyzer ===
I can help you analyze and summarize content from multiple websites.
Enter 'exit' to quit at any time.\n""")
    
    while True:
        try:
            user_input = input("\nYou (enter URLs separated by commas or type a question): ").strip()
            
            if user_input.lower() in ["exit", "quit"]:
                print("\nGoodbye!")
                break
                
            # Check if input looks like URLs
            if any(proto in user_input.lower() for proto in ['http://', 'https://', 'www.']):
                urls = [url.strip() for url in user_input.split(',') if url.strip()]
                print(f"\nStarting analysis of {len(urls)} websites...")
                
                # Process websites and get summaries
                results = await process_websites(urls)
                
                # Display results
                print("\n" + "="*50)
                print(f"COMPLETED ANALYSIS: {len(results)} websites processed")
                print("="*50)
                
                for i, result in enumerate(results, 1):
                    print(f"\n{i}. {result['title']} ({result['url']})")
                    print("-" * 80)
                    print(result['summary'])
                    print("\n" + "-" * 80)
                
                # Offer to save results
                save = input("\nWould you like to save these results to a file? (y/n): ").strip().lower()
                if save == 'y':
                    filename = input("Enter filename (default: website_summaries.json): ").strip() or "website_summaries.json"
                    with open(filename, 'w', encoding='utf-8') as f:
                        json.dump(results, f, indent=2, ensure_ascii=False)
                    print(f"Results saved to {filename}")
                    
            else:
                # Handle regular chat
                result = agent_executor.invoke({"input": user_input})
                print(f"\nAssistant: {result['output']}")
                
        except KeyboardInterrupt:
            print("\nOperation cancelled by user.")
            break
        except Exception as e:
            print(f"\nError: {str(e)}")

def main():
    asyncio.run(main_async())

if __name__ == "__main__":
    main()
