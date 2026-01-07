# context_manager.py
"""
Persistent storage and retrieval of command contexts for cross-session learning.
"""
import json
import os
from typing import Dict, List, Optional
from datetime import datetime
from gemini_vlm import CommandContext


class ContextManager:
    """Manages persistent storage and retrieval of command contexts."""
    
    def __init__(self, storage_dir: str = "./contexts"):
        """
        Initialize context manager.
        
        Args:
            storage_dir: Directory to store context files
        """
        self.storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)
    
    def save_context(self, context: CommandContext, task_id: Optional[str] = None) -> str:
        """
        Save a command context to disk.
        
        Args:
            context: CommandContext object to save
            task_id: Optional task identifier (auto-generated if None)
        
        Returns:
            Path to saved file
        """
        if task_id is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            task_id = f"task_{timestamp}"
        
        filename = f"{task_id}.json"
        filepath = os.path.join(self.storage_dir, filename)
        
        # Convert context to dictionary
        context_dict = context.to_dict()
        context_dict["task_id"] = task_id
        context_dict["saved_at"] = datetime.now().isoformat()
        
        # Save to file
        with open(filepath, "w") as f:
            json.dump(context_dict, f, indent=2, default=str)
        
        return filepath
    
    def load_context(self, task_id: str) -> Optional[CommandContext]:
        """
        Load a command context from disk.
        
        Args:
            task_id: Task identifier
        
        Returns:
            CommandContext object or None if not found
        """
        filename = f"{task_id}.json"
        filepath = os.path.join(self.storage_dir, filename)
        
        if not os.path.exists(filepath):
            return None
        
        with open(filepath, "r") as f:
            context_dict = json.load(f)
        
        # Reconstruct CommandContext
        context = CommandContext(context_dict["task_goal"])
        context.distribution_status = context_dict.get("distribution_status")
        context.command_history = context_dict.get("command_history", [])
        context.learned_patterns = context_dict.get("learned_patterns", [])
        
        return context
    
    def search_similar_tasks(self, task_goal: str, limit: int = 5) -> List[Dict]:
        """
        Search for similar tasks based on task goal.
        
        Args:
            task_goal: Current task goal to find similar tasks for
            limit: Maximum number of results to return
        
        Returns:
            List of context dictionaries for similar tasks
        """
        similar_contexts = []
        
        # Get all context files
        if not os.path.exists(self.storage_dir):
            return []
        
        for filename in os.listdir(self.storage_dir):
            if not filename.endswith(".json"):
                continue
            
            filepath = os.path.join(self.storage_dir, filename)
            try:
                with open(filepath, "r") as f:
                    context_dict = json.load(f)
                
                # Simple keyword-based similarity (could be improved with embeddings)
                stored_goal = context_dict.get("task_goal", "").lower()
                current_goal = task_goal.lower()
                
                # Count common words
                stored_words = set(stored_goal.split())
                current_words = set(current_goal.split())
                common_words = stored_words.intersection(current_words)
                
                if len(common_words) > 0:
                    similarity_score = len(common_words) / max(len(stored_words), len(current_words))
                    similar_contexts.append({
                        "context": context_dict,
                        "similarity": similarity_score,
                        "task_id": context_dict.get("task_id", filename.replace(".json", ""))
                    })
            except Exception as e:
                print(f"Error loading context file {filename}: {e}")
                continue
        
        # Sort by similarity and return top results
        similar_contexts.sort(key=lambda x: x["similarity"], reverse=True)
        return similar_contexts[:limit]
    
    def format_historical_context(self, similar_contexts: List[Dict]) -> str:
        """
        Format historical contexts for inclusion in prompts.
        
        Args:
            similar_contexts: List of similar context dictionaries from search_similar_tasks
        
        Returns:
            Formatted string with historical context
        """
        if len(similar_contexts) == 0:
            return ""
        
        formatted = "\n--- RELEVANT HISTORICAL EXPERIENCES ---\n"
        
        for i, item in enumerate(similar_contexts, 1):
            context_dict = item["context"]
            similarity = item["similarity"]
            
            formatted += f"\nExperience {i} (Similarity: {similarity:.2f}):\n"
            formatted += f"Task: {context_dict.get('task_goal', 'N/A')}\n"
            
            # Show successful commands
            successful_commands = [
                c for c in context_dict.get("command_history", [])
                if c.get("success", False)
            ]
            if successful_commands:
                formatted += "Successful commands:\n"
                for cmd in successful_commands[:3]:  # Top 3 successful
                    formatted += f"  - Level {cmd.get('abstraction_level', '?')}: {cmd.get('command', 'N/A')}\n"
            
            # Show learned patterns
            patterns = context_dict.get("learned_patterns", [])
            if patterns:
                formatted += f"Learned: {', '.join(patterns[:2])}\n"
        
        formatted += "\n"
        return formatted
    
    def extract_learned_patterns(self, context: CommandContext) -> List[str]:
        """
        Extract learned patterns from a completed context.
        
        Args:
            context: CommandContext object
        
        Returns:
            List of learned pattern strings
        """
        patterns = []
        
        # Analyze successful commands by abstraction level
        successful_by_level = {}
        for cmd in context.command_history:
            if cmd.get("success", False):
                level = cmd.get("abstraction_level", 0)
                if level not in successful_by_level:
                    successful_by_level[level] = []
                successful_by_level[level].append(cmd.get("command", ""))
        
        # Pattern: Which abstraction level worked best
        if successful_by_level:
            best_level = max(successful_by_level.keys(), 
                           key=lambda k: len(successful_by_level[k]))
            patterns.append(f"Abstraction level {best_level} was most effective for this task")
        
        # Pattern: Distribution status insights
        if context.distribution_status:
            status = context.distribution_status.get("status", "")
            if status == "out-of-distribution":
                patterns.append("Objects were out-of-distribution, required lower-level commands")
        
        return patterns

