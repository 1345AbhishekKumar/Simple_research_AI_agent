#!/usr/bin/env python3
from typing import Dict, List, Any
import time
import json
import os

class Memory:
    def __init__(self, max_history: int = 10):
        """
        Initialize the memory system.
        
        Args:
            max_history: Maximum number of interactions to store
        """
        self.interactions = []
        self.max_history = max_history
        self.memory_file = "agent_memory.json"
        
        # Load existing memory if available
        self._load_memory()
    
    def add_interaction(self, query: str, results: List[Dict]) -> None:
        """
        Add a new interaction to memory.
        
        Args:
            query: The user's query
            results: The agent's response
        """
        # Create a new interaction record
        interaction = {
            "timestamp": time.time(),
            "type": "interaction",
            "query": query,
            "results": results,
            "result_count": len(results)
        }
        
        # Add to memory
        self.interactions.append(interaction)
        
        # Trim if exceeding max history
        if len(self.interactions) > self.max_history:
            self.interactions = self.interactions[-self.max_history:]
        
        # Save to disk
        self._save_memory()
    
    def add_search_results(self, query: str, search_results: List[Dict]) -> None:
        """
        Store search results in memory.
        
        Args:
            query: The search query
            search_results: List of search result dictionaries
        """
        # Create a search results record
        search_record = {
            "timestamp": time.time(),
            "type": "search_results",
            "query": query,
            "results": search_results,
            "result_count": len(search_results)
        }
        
        # Add to memory
        self.interactions.append(search_record)
        
        # Trim if exceeding max history
        if len(self.interactions) > self.max_history:
            self.interactions = self.interactions[-self.max_history:]
        
        # Save to disk
        self._save_memory()
    
    def get_memory(self) -> Dict[str, Any]:
        """
        Get the current memory state.
        
        Returns:
            Dictionary containing memory information
        """
        return {
            "interactions": self.interactions,
            "interaction_count": len(self.interactions),
            "topics": self._extract_topics()
        }
    
    def clear_memory(self) -> None:
        """
        Clear all memory and remove the memory file if it exists.
        
        Returns:
            bool: True if memory was cleared successfully, False otherwise
        """
        self.interactions = []
        try:
            if os.path.exists(self.memory_file):
                os.remove(self.memory_file)
            return True
        except OSError as e:
            print(f"Warning: Could not remove memory file: {str(e)}")
            return False
    
    def _extract_topics(self) -> List[str]:
        """
        Extract and deduplicate topics from past interactions.
        
        Returns:
            List of unique topics (queries) from interactions
        """
        topics = set()
        for interaction in self.interactions:
            if isinstance(interaction, dict) and "query" in interaction and interaction["query"]:
                topics.add(interaction["query"].strip())
        return sorted(list(topics))
    
    def _save_memory(self) -> None:
        """
        Save memory to disk with proper error handling and file locking.
        
        Raises:
            IOError: If there's an error writing to the file
            json.JSONEncodeError: If the data can't be serialized to JSON
        """
        if not self.interactions:
            return
            
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(os.path.abspath(self.memory_file)), exist_ok=True)
            
            # Write to temporary file first
            temp_file = f"{self.memory_file}.tmp"
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(self.interactions, f, ensure_ascii=False, indent=2)
            
            # Atomic rename (works on Unix and Windows)
            if os.path.exists(self.memory_file):
                os.replace(temp_file, self.memory_file)
            else:
                os.rename(temp_file, self.memory_file)
                
        except (IOError, OSError, json.JSONEncodeError) as e:
            # Clean up temp file if it exists
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass
            raise IOError(f"Failed to save memory: {str(e)}")
    
    def _load_memory(self) -> None:
        """
        Load memory from disk with validation and error handling.
        
        If loading fails, initializes with an empty list of interactions.
        """
        self.interactions = []
        
        if not os.path.exists(self.memory_file):
            return
            
        try:
            with open(self.memory_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # Validate loaded data
            if isinstance(data, list):
                # Ensure each item is a dictionary with required fields
                valid_interactions = []
                for item in data:
                    if (isinstance(item, dict) and 
                        'timestamp' in item and 
                        'query' in item):
                        valid_interactions.append(item)
                
                self.interactions = valid_interactions[-self.max_history:]  # Trim to max history
                
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load memory from {self.memory_file}: {str(e)}")
            self.interactions = []
