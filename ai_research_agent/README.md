# Deep Research AI Agent

This is an advanced AI-powered research agent that provides comprehensive, multi-source, high-quality research on any given topic. It combines web scraping, content analysis, and advanced AI capabilities from Google Gemini and Anthropic Claude to generate detailed research reports with proper citations and cross-validation.

## Features

- **Advanced Input Processing:**
  - Accept natural language research topics or direct URLs as input
  - Process lists of URLs for comprehensive multi-source analysis
  - Find authoritative, diverse sources (at least 10) for each research topic

- **Sophisticated Data Collection:**
  - Scrape and extract clean, relevant content from webpages
  - Remove ads, navigation elements, scripts, and other noise
  - Extract metadata like titles, authors, and publish dates when available
  - Handle large numbers of sources with batch processing

- **Multi-API Intelligence:**
  - Leverage Google Gemini API for contextual understanding and synthesis
  - Utilize Anthropic Claude API for critical analysis and summarization
  - Fall back to rule-based methods when APIs are unavailable

- **Deep Research Capabilities:**
  - Cross-validate information across multiple sources
  - Identify key themes, consensus points, and conflicts between sources
  - Highlight unique insights from individual sources
  - Provide references to original sources for all claims

- **Comprehensive Output:**
  - Generate well-structured research reports with proper sections
  - Include executive summaries and detailed findings
  - Organize information by themes or subtopics
  - Provide complete source lists with metadata

- **Advanced Features:**
  - Handle follow-up questions on previous research topics
  - Maintain conversation memory for multi-turn interactions
  - Process URLs in batches to avoid rate limits
  - Implement error handling for inaccessible sources

## Installation

1. Clone the repository or navigate to the project directory:

   ```bash
   cd ai_research_agent
   ```

2. Install dependencies:

   ```bash
   pip3 install -r requirements.txt
   ```

3. Set up environment variables for the AI APIs:
   Create a `.env` file with the following variables:

   ```plaintext
   # For basic functionality
   SERPAPI_KEY=your_serpapi_key
   GOOGLE_API_KEY=your_google_api_key
   GOOGLE_CSE_ID=your_google_cse_id
   
   # For advanced AI capabilities
   GEMINI_API_KEY=your_google_gemini_api_key
   CLAUDE_API_KEY=your_anthropic_claude_api_key
   OPENAI_API_KEY=your_openai_api_key
   ```

## Usage

### Basic Agent (Simple Summaries)

Run the basic agent with a topic or URLs:

```bash
python3 main.py "Artificial intelligence trends 2023"
```

Or with multiple URLs:

```bash
python3 main.py "https://en.wikipedia.org/wiki/Artificial_intelligence, https://www.ibm.com/topics/artificial-intelligence"
```

### Deep Research Agent (Comprehensive Analysis)

Run the deep research agent for comprehensive analysis:

```bash
python3 deep_research_agent.py "Impact of climate change on agriculture"
```

Follow-up on previous research:

```bash
python3 deep_research_agent.py --topic "Impact of climate change on agriculture" --followup "What are the most effective mitigation strategies?"
```

### As a Library

Using the basic agent:

```python
import asyncio
from main import AIResearchAgent

async def main():
    agent = AIResearchAgent()
    results = await agent.process_input("Climate change impacts")
    
    for result in results:
        print(result["summary"])
        print(result["key_points"])
        print(result["source"])

# Run the async function
asyncio.run(main())
```

Using the deep research agent:

```python
import asyncio
from deep_research_agent import DeepResearchAgent

async def main():
    agent = DeepResearchAgent()
    result = await agent.process_input("Quantum computing applications in finance")
    
    # Print the comprehensive research report
    print(result["report"])
    
    # Process a follow-up question
    followup = await agent.process_followup(
        "Quantum computing applications in finance",
        "What are the security implications?"
    )
    print(followup["response"])

# Run the async function
asyncio.run(main())
```

## Output Format

### Basic Agent Output

The basic agent returns a list of structured summaries for each processed URL:

```markdown
## Summary
[2-3 concise sentences summarizing the main content]

## Key Points
- [Key point 1]
- [Key point 2]
- [Key point 3]

## Source
- URL: [page URL]
- Title: [page title]
```

### Deep Research Agent Output

The deep research agent returns a comprehensive research report with these sections:

```markdown
# Research Report: [Topic]

## Research Topic
[The original research topic/question]

## Executive Summary
[A concise overview of all findings, synthesized across sources]

## Detailed Findings
[Organized by themes with in-depth analysis]

### Theme 1
[Analysis of this theme with consensus and disagreements]

### Theme 2
[Analysis of this theme with consensus and disagreements]

## Source List
1. [Title 1] - [URL 1]
2. [Title 2] - [URL 2]
...
```

## Error Handling

If a URL cannot be scraped, the agent will note the error and continue processing other URLs. The agent also handles:

- Rate limiting by processing URLs in batches
- API failures with graceful fallbacks
- Invalid inputs with helpful error messages
- Large content with appropriate chunking strategies

## System Architecture

The Deep Research Agent consists of several components:

1. **Input Processing**: Handles research topics or direct URLs
2. **Web Search**: Finds relevant, authoritative sources using search APIs
3. **Content Extraction**: Scrapes and cleans webpage content asynchronously
4. **AI Analysis Layer**:
   - **Summarization**: Creates concise summaries of each source
   - **Theme Identification**: Finds common topics across sources
   - **Cross-validation**: Compares information for consensus and conflicts
   - **Report Generation**: Creates comprehensive research reports
5. **Memory System**: Maintains context for follow-up questions

## Project Structure

```plaintext
ai_research_agent/
├── main.py                # Basic agent for simple summarization
├── deep_research_agent.py # Advanced agent with cross-validation
├── ai_models.py          # Google Gemini & Anthropic Claude integration
├── scraper.py            # Asynchronous web scraping functionality
├── search.py             # Web search implementation
├── summarizer.py         # Content summarization module
├── memory.py             # Conversational memory management
├── utils.py              # Utility functions
└── requirements.txt      # Dependencies
```

## Customization

### Setting Up Real Search APIs

To use a real search API instead of the mock implementation:

1. Obtain API keys for your preferred search service (Google CSE, SerpAPI, etc.)
2. Add the keys to your `.env` file
3. Uncomment and modify the appropriate search function in `search.py`

### Configuring AI Models

For optimal performance, both Google Gemini and Anthropic Claude APIs should be configured:

1. Get API keys for both services
2. Add them to your `.env` file as shown in the Installation section
3. The agent will automatically use the available models, with smart fallbacks if only one is available

### Extending the Agent

The agent can be extended with additional capabilities:

- Add more AI model integrations in `ai_models.py`
- Implement domain-specific analysis functions
- Create custom output formats for specialized research needs
- Add data visualization components for research insights

## License

This project is licensed under the MIT License - see the LICENSE file for details.
