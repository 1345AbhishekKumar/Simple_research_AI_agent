#!/usr/bin/env python3
from typing import Dict, List
import re
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def summarize_content(text: str, title: str, url: str) -> Dict:
    """
    Summarize the content of a webpage.
    
    This function can use different summarization techniques:
    1. Rule-based extraction (implemented below)
    2. OpenAI API for AI-based summarization
    3. Other NLP libraries like spaCy, NLTK, or transformers
    
    Args:
        text: The text content of the webpage
        title: The title of the webpage
        url: The URL of the webpage
        
    Returns:
        Dictionary with summary, key points, and source information
    """
    # For a production environment, consider using OpenAI API
    # Uncomment the following to use OpenAI (requires API key)
    # return summarize_with_openai(text, title, url)
    
    # Use rule-based summarization as a fallback
    return rule_based_summarization(text, title, url)

def rule_based_summarization(text: str, title: str, url: str) -> Dict:
    """
    A simple rule-based summarization technique.
    
    Args:
        text: The text content of the webpage
        title: The title of the webpage
        url: The URL of the webpage
        
    Returns:
        Dictionary with summary, key points, and source information
    """
    # Clean up text
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Split into sentences (simple implementation)
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    
    # Get the first few sentences as a summary (max 3)
    summary_sentences = sentences[:min(3, len(sentences))]
    summary = " ".join(summary_sentences)
    
    # Extract key points (here we're just taking a few more sentences)
    # In a real implementation, use NLP techniques to identify important sentences
    key_points = []
    
    # Try to find bullet points in the text
    bullet_pattern = r'[\*\-•]([^\*\-•\n]+)'
    bullets = re.findall(bullet_pattern, text)
    
    if bullets:
        # Use bullet points if found
        key_points = [b.strip() for b in bullets[:5]]
    else:
        # Otherwise use sentences as key points
        for i, sentence in enumerate(sentences[min(3, len(sentences)):min(8, len(sentences))]):
            if len(sentence) > 20:  # Only include substantial sentences
                key_points.append(sentence)
            if len(key_points) >= 3:
                break
    
    # Limit to 3 key points
    key_points = key_points[:3]
    
    return {
        "summary": summary if summary else "No content available for summarization.",
        "key_points": key_points if key_points else ["No key points could be extracted."],
        "source": {
            "url": url,
            "title": title
        }
    }

# Uncomment and implement if you have an OpenAI API key
# """
# import openai

# def summarize_with_openai(text: str, title: str, url: str) -> Dict:
#     """
#     Use OpenAI's API to generate a summary and key points.
    
#     Args:
#         text: The text content of the webpage
#         title: The title of the webpage
#         url: The URL of the webpage
        
#     Returns:
#         Dictionary with summary, key points, and source information
#     """
#     # Initialize OpenAI client
#     openai.api_key = os.getenv("OPENAI_API_KEY")
    
#     # Truncate text if it's too long
#     max_length = 4000  # Adjust based on token limits of your model
#     if len(text) > max_length:
#         text = text[:max_length] + "..."
    
#     try:
#         # Create a system prompt for the summary
#         prompt = f'''
#         Summarize the following webpage content in 2-3 concise sentences, then extract exactly 3 key points.
#         Format your response exactly as follows:
        
#         Summary: [your 2-3 sentence summary here]
        
#         Key Points:
#         - [key point 1]
#         - [key point 2]
#         - [key point 3]
        
#         Webpage Title: {title}
#         Webpage Content: {text}
#         '''
        
#         # Call the OpenAI API
#         response = openai.chat.completions.create(
#             model="gpt-3.5-turbo",
#             messages=[
#                 {"role": "system", "content": "You are a helpful assistant that summarizes webpage content."},
#                 {"role": "user", "content": prompt}
#             ],
#             temperature=0.3,
#             max_tokens=300
#         )
        
#         # Extract the response text
#         result = response.choices[0].message.content
        
#         # Parse the results
#         summary_match = re.search(r'Summary: (.*?)(?:\n\n|\Z)', result, re.DOTALL)
#         summary = summary_match.group(1).strip() if summary_match else "No summary generated."
        
#         # Extract key points
#         key_points_pattern = r'Key Points:\s*(.+?)(?:\n\n|\Z)'
#         key_points_match = re.search(key_points_pattern, result, re.DOTALL)
        
#         key_points = []
#         if key_points_match:
#             key_points_text = key_points_match.group(1)
#             key_points = [pt.strip().lstrip('- ') for pt in key_points_text.split('\n') if pt.strip()]
        
#         if not key_points:
#             key_points = ["No key points could be extracted."]
        
#         return {
#             "summary": summary,
#             "key_points": key_points,
#             "source": {
#                 "url": url,
#                 "title": title
#             }
#         }
#     except Exception as e:
#         # Fallback to rule-based summarization if API call fails
#         print(f"OpenAI API error: {str(e)}")
#         return rule_based_summarization(text, title, url)
# """
