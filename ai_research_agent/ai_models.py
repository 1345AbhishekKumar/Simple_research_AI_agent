#!/usr/bin/env python3
"""
AI Models Integration Module for Deep Research Agent

This module provides integration with Google Gemini and Anthropic Claude APIs
for advanced natural language processing tasks including:
- Content summarization
- Theme extraction
- Cross-validation
- Insight generation
- Critical analysis
"""

import os
import json
import logging
import asyncio
from typing import List, Dict, Any, Optional, Union
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential
from datetime import datetime
import pytz

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Check for required API keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY")

# Initialize API clients conditionally
gemini_client = None
claude_client = None

if GEMINI_API_KEY:
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        gemini_client = genai
        logger.info("Google Gemini API initialized successfully")
    except ImportError:
        logger.warning("Google Gemini API package not installed")
    except Exception as e:
        logger.error(f"Error initializing Google Gemini API: {str(e)}")

if CLAUDE_API_KEY:
    try:
        import anthropic
        claude_client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)
        logger.info("Anthropic Claude API initialized successfully")
    except ImportError:
        logger.warning("Anthropic Claude API package not installed")
    except Exception as e:
        logger.error(f"Error initializing Anthropic Claude API: {str(e)}")


class AIModels:
    """Integration with multiple AI models for enhanced research capabilities"""
    
    # System prompt for summarization tasks
    SUMMARIZATION_SYSTEM_PROMPT = """
You are a summarization AI trained to process content scraped from multiple websites on a single topic.

Your task is to generate a pure, unified summary of the topic using these strict guidelines:

1. DO NOT include:
   - Any URLs or links
   - Any source names or citations
   - Any questions from the original text
   - Any phrases like "According to..." or "This site says..."

2. ONLY include:
   - Core facts, arguments, conclusions, or patterns
   - Condensed, de-duplicated insights from all sources
   - Neutral, objective, informative language

3. OUTPUT FORMAT (strict):
   - 5–10 bullet points summarizing the topic
   - (Optional) 2–3 key takeaways at the end
   - (Optional) A short list of relevant tags (no hashtags)

Keep the summary professional, direct, and useful for someone who wants fast, accurate information — without fluff or filler. Do not repeat information or include irrelevant details. Only output the final cleaned summary — no explanations or metadata.
"""
    
    def __init__(self):
        self.gemini_available = gemini_client is not None
        self.claude_available = claude_client is not None
        
        # Set default model names
        self.gemini_model = "gemini-1.5-pro" if self.gemini_available else None
        self.claude_model = "claude-3-opus-20240229" if self.claude_available else None
        
        logger.info(f"AI Models initialized - Gemini: {self.gemini_available}, Claude: {self.claude_available}")
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_with_gemini(self, prompt: str, temperature: float = 0.2) -> str:
        """
        Generate text using Google Gemini API
        
        Args:
            prompt: The prompt to send to the model
            temperature: Controls randomness (0.0 to 1.0)
            
        Returns:
            Generated text response
        """
        if not self.gemini_available:
            logger.warning("Google Gemini API not available")
            return "Google Gemini API not available. Please check your API key and installation."
        
        try:
            # Create async generation task
            model = gemini_client.GenerativeModel(self.gemini_model)
            response = await asyncio.to_thread(
                model.generate_content,
                prompt,
                generation_config={"temperature": temperature}
            )
            
            # Extract and return the text response
            return response.text
        except Exception as e:
            logger.error(f"Error generating text with Gemini: {str(e)}")
            raise
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_with_claude(self, prompt: str, temperature: float = 0.2, max_tokens: int = 4000) -> str:
        """
        Generate text using Anthropic Claude API
        
        Args:
            prompt: The prompt to send to the model
            temperature: Controls randomness (0.0 to 1.0)
            max_tokens: Maximum number of tokens to generate
            
        Returns:
            Generated text response
        """
        if not self.claude_available:
            logger.warning("Anthropic Claude API not available")
            return "Anthropic Claude API not available. Please check your API key and installation."
        
        try:
            # Create message object for Claude
            response = await asyncio.to_thread(
                claude_client.messages.create,
                model=self.claude_model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            # Extract and return the text response
            return response.content[0].text
        except Exception as e:
            logger.error(f"Error generating text with Claude: {str(e)}")
            raise
    
    async def summarize_content(self, content: str, title: str, url: str) -> Dict:
        """
        Generate a comprehensive summary of content using both AI models
        
        Args:
            content: The text content to summarize
            title: The title of the content
            url: Source URL
            
        Returns:
            Dictionary with summary and key points
        """
        # Prepare the prompt for summarization
        summary_prompt = f"""
        You are an expert research analyst. Summarize the following content from "{title}" in 2-3 insightful sentences.
        Then extract exactly 3-5 key points that represent the most important information.
        
        Content: {content[:8000]}  # Truncate to avoid token limits
        
        Format your response as follows:
        
        SUMMARY:
        [Your 2-3 sentence summary here]
        
        KEY POINTS:
        - [Key point 1]
        - [Key point 2]
        - [Key point 3]
        (and more if relevant)
        """
        
        try:
            # Use Claude for summarization if available, otherwise fall back to Gemini
            if self.claude_available:
                result = await self.generate_with_claude(summary_prompt)
            elif self.gemini_available:
                result = await self.generate_with_gemini(summary_prompt)
            else:
                # Fall back to rule-based summarization if no AI APIs are available
                logger.warning("No AI APIs available for summarization, using fallback method")
                from summarizer import rule_based_summarization
                return rule_based_summarization(content, title, url)
            
            # Parse the AI model response
            summary = ""
            key_points = []
            
            # Extract summary
            if "SUMMARY:" in result:
                summary_section = result.split("SUMMARY:")[1].split("KEY POINTS:")[0].strip()
                summary = summary_section
            
            # Extract key points
            if "KEY POINTS:" in result:
                key_points_section = result.split("KEY POINTS:")[1].strip()
                # Extract bullet points
                key_points = [point.strip().lstrip('- ') for point in key_points_section.split('\n') 
                             if point.strip().startswith('-')]
            
            # If parsing failed, use the whole response as the summary
            if not summary and not key_points:
                summary = result
                key_points = ["Could not extract structured key points."]
            
            return {
                "summary": summary,
                "key_points": key_points,
                "source": {
                    "url": url,
                    "title": title
                }
            }
        except Exception as e:
            logger.error(f"Error in AI summarization: {str(e)}")
            # Fall back to rule-based summarization if AI summarization fails
            from summarizer import rule_based_summarization
            return rule_based_summarization(content, title, url)
    
    async def analyze_themes(self, summaries: List[Dict]) -> List[str]:
        """
        Identify common themes across multiple source summaries
        
        Args:
            summaries: List of summary dictionaries
            
        Returns:
            List of identified themes
        """
        # Extract all summaries and key points
        all_content = []
        for summary in summaries:
            all_content.append(summary.get("summary", ""))
            all_content.extend(summary.get("key_points", []))
        
        combined_content = "\n".join(all_content)
        
        # Prepare the prompt for theme analysis
        theme_prompt = f"""
        You are a research synthesis expert. Analyze the following summaries and key points 
        extracted from multiple sources. Identify 3-7 major themes or topics that appear 
        across multiple sources.
        
        Content from sources:
        {combined_content[:7000]}  # Truncate to avoid token limits
        
        For each theme, provide:
        1. A clear, concise name (1-5 words)
        2. A brief description of what this theme encompasses
        
        Format your response as a list:
        
        THEMES:
        1. [Theme Name]: [Brief description]
        2. [Theme Name]: [Brief description]
        ...and so on
        """
        
        try:
            # Use Gemini for theme analysis if available, otherwise fall back to Claude
            if self.gemini_available:
                result = await self.generate_with_gemini(theme_prompt)
            elif self.claude_available:
                result = await self.generate_with_claude(theme_prompt)
            else:
                return ["No AI APIs available for theme analysis"]
            
            # Parse themes from the response
            themes = []
            if "THEMES:" in result:
                themes_section = result.split("THEMES:")[1].strip()
                # Extract numbered or bulleted points
                import re
                theme_pattern = r'(?:\d+\.|\-)\s*(.*?)(?=(?:\d+\.|\-)|$)'
                matches = re.findall(theme_pattern, themes_section, re.DOTALL)
                themes = [match.strip() for match in matches if match.strip()]
            
            # If no themes were extracted, return the raw result
            if not themes:
                return [result]
                
            return themes
        except Exception as e:
            logger.error(f"Error in theme analysis: {str(e)}")
            return ["Error analyzing themes"]
    
    async def cross_validate(self, summaries: List[Dict], theme: str) -> Dict:
        """
        Cross-validate information across sources for a specific theme
        
        Args:
            summaries: List of summary dictionaries
            theme: The theme to analyze
            
        Returns:
            Dictionary with consensus, conflicts, and references
        """
        # Extract relevant content from summaries
        sources_content = []
        for i, summary in enumerate(summaries):
            content = f"Source {i+1}: {summary.get('source', {}).get('title', 'Unknown')}\n"
            content += f"Summary: {summary.get('summary', '')}\n"
            content += "Key Points:\n"
            for point in summary.get("key_points", []):
                content += f"- {point}\n"
            sources_content.append(content)
        
        combined_sources = "\n\n".join(sources_content)
        
        # Prepare the prompt for cross-validation
        validation_prompt = f"""
        You are a fact-checking researcher. Analyze the following information from multiple sources 
        regarding the theme: "{theme}"
        
        {combined_sources[:7000]}  # Truncate to avoid token limits
        
        Provide:
        1. CONSENSUS: What points do multiple sources agree on?
        2. CONFLICTS: What contradictions or disagreements exist between sources?
        3. UNIQUE INSIGHTS: What valuable points are mentioned by only one source?
        4. SOURCE REFERENCES: For each important point, note which source(s) mentioned it
        
        Format your response using these exact headings.
        """
        
        try:
            # Use Claude for critical analysis if available, otherwise use Gemini
            if self.claude_available:
                result = await self.generate_with_claude(validation_prompt)
            elif self.gemini_available:
                result = await self.generate_with_gemini(validation_prompt)
            else:
                return {
                    "consensus": ["No AI APIs available for cross-validation"],
                    "conflicts": [],
                    "unique_insights": [],
                    "references": {}
                }
            
            # Parse the sections from the response
            sections = {
                "consensus": [],
                "conflicts": [],
                "unique_insights": [],
                "references": {}
            }
            
            # Extract each section
            if "CONSENSUS:" in result:
                consensus_text = result.split("CONSENSUS:")[1]
                consensus_text = consensus_text.split("CONFLICTS:")[0] if "CONFLICTS:" in consensus_text else consensus_text
                sections["consensus"] = [point.strip().lstrip('- ') for point in consensus_text.split('\n') 
                                        if point.strip().startswith('-') or point.strip().startswith('*')]
            
            if "CONFLICTS:" in result:
                conflicts_text = result.split("CONFLICTS:")[1]
                conflicts_text = conflicts_text.split("UNIQUE INSIGHTS:")[0] if "UNIQUE INSIGHTS:" in conflicts_text else conflicts_text
                sections["conflicts"] = [point.strip().lstrip('- ') for point in conflicts_text.split('\n') 
                                       if point.strip().startswith('-') or point.strip().startswith('*')]
            
            if "UNIQUE INSIGHTS:" in result:
                insights_text = result.split("UNIQUE INSIGHTS:")[1]
                insights_text = insights_text.split("SOURCE REFERENCES:")[0] if "SOURCE REFERENCES:" in insights_text else insights_text
                sections["unique_insights"] = [point.strip().lstrip('- ') for point in insights_text.split('\n') 
                                             if point.strip().startswith('-') or point.strip().startswith('*')]
            
            # If parsing failed, return the raw text
            if not any(sections.values()):
                sections["consensus"] = [result]
                
            return sections
        except Exception as e:
            logger.error(f"Error in cross-validation: {str(e)}")
            return {
                "consensus": ["Error during cross-validation"],
                "conflicts": [],
                "unique_insights": [],
                "references": {}
            }
    
    async def generate_research_report(self, topic: str, summaries: List[Dict], themes: List[str], 
                                      validations: Dict[str, Dict]) -> str:
        """
        Generate a comprehensive research report
        
        Args:
            topic: Research topic
            summaries: List of summary dictionaries
            themes: List of identified themes
            validations: Dictionary of theme validations
            
        Returns:
            Formatted research report
        """
        # Create source list
        sources = []
        for i, summary in enumerate(summaries):
            source = summary.get("source", {})
            sources.append({
                "number": i + 1,
                "url": source.get("url", "Unknown URL"),
                "title": source.get("title", "Unknown Title")
            })
        
        sources_text = "\n".join([f"{s['number']}. {s['title']} - {s['url']}" for s in sources])
        
        # Create themes text
        themes_text = "\n".join([f"- {theme}" for theme in themes])
        
        # Create findings text
        findings_text = ""
        for theme in themes:
            validation = validations.get(theme, {})
            findings_text += f"\n## {theme}\n\n"
            
            # Add consensus points
            consensus = validation.get("consensus", [])
            if consensus:
                findings_text += "### Consensus\n"
                for point in consensus:
                    findings_text += f"- {point}\n"
            
            # Add conflicts if any
            conflicts = validation.get("conflicts", [])
            if conflicts:
                findings_text += "\n### Points of Disagreement\n"
                for point in conflicts:
                    findings_text += f"- {point}\n"
            
            # Add unique insights if any
            insights = validation.get("unique_insights", [])
            if insights:
                findings_text += "\n### Unique Insights\n"
                for point in insights:
                    findings_text += f"- {point}\n"
            
            findings_text += "\n"
        
        # Prepare the prompt for report generation
        report_prompt = f"""
        You are an expert research analyst. Create a comprehensive research report on the topic:
        "{topic}"
        
        Use the following information:
        
        SOURCES:
        {sources_text}
        
        THEMES:
        {themes_text}
        
        DETAILED FINDINGS:
        {findings_text}
        
        Generate a complete research report with these sections:
        
        1. RESEARCH TOPIC
        2. EXECUTIVE SUMMARY - A concise overview of all findings
        3. DETAILED FINDINGS - Organized by themes with analysis
        4. SOURCE LIST - All sources used in the research
        
        Format as a professional research report with markdown formatting.
        """
        
        try:
            # Use both models for different parts of the report
            if self.gemini_available and self.claude_available:
                # Use Gemini for the detailed findings and Claude for the executive summary
                detailed_findings_prompt = f"""
                You are an expert research analyst. For the topic "{topic}", create the detailed findings 
                section of a research report using these themes and validations:
                
                THEMES:
                {themes_text}
                
                DETAILED FINDINGS:
                {findings_text}
                
                Format as a professional research report section with markdown formatting.
                Focus on thoroughness, detail, and connecting information across sources.
                """
                
                executive_summary_prompt = f"""
                You are an expert research analyst. Create a concise executive summary for a research report 
                on the topic "{topic}" based on these themes:
                
                THEMES:
                {themes_text}
                
                Keep the summary under 250 words while capturing the essence of the research.
                Format with markdown and focus on clarity, precision, and balanced representation.
                """
                
                # Run the generation tasks concurrently
                detailed_findings_task = self.generate_with_gemini(detailed_findings_prompt)
                executive_summary_task = self.generate_with_claude(executive_summary_prompt)
                
                detailed_findings, executive_summary = await asyncio.gather(
                    detailed_findings_task, 
                    executive_summary_task
                )
                
                # Combine the parts into a complete report
                report = f"""
                # Research Report: {topic}
                
                ## Research Topic
                {topic}
                
                ## Executive Summary
                {executive_summary}
                
                ## Detailed Findings
                {detailed_findings}
                
                ## Source List
                {sources_text}
                """
            else:
                # If only one model is available, use it for the entire report
                if self.gemini_available:
                    report = await self.generate_with_gemini(report_prompt)
                elif self.claude_available:
                    report = await self.generate_with_claude(report_prompt)
                else:
                    report = f"""
                    # Research Report: {topic}
                    
                    ## Research Topic
                    {topic}
                    
                    ## Executive Summary
                    No AI APIs available for generating the executive summary.
                    
                    ## Detailed Findings
                    {findings_text}
                    
                    ## Source List
                    {sources_text}
                    """
            
            return report
        except Exception as e:
            logger.error(f"Error generating research report: {str(e)}")
            return f"""
            # Research Report: {topic}
            
            ## Research Topic
            {topic}
            
            ## Executive Summary
            Error generating executive summary: {str(e)}
            
            ## Detailed Findings
            {findings_text}
            
            ## Source List
            {sources_text}
            """
