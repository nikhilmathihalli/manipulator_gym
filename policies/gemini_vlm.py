# gemini_vlm.py
import os
from PIL import Image
import google.generativeai as genai
from dotenv import load_dotenv
import json
import numpy as np
from typing import Dict, List, Optional, Tuple

# Load environment variables from .env file
load_dotenv()

genai.configure(api_key=os.environ["GEMINI_API_KEY"])
# UPDATE TO GENERATE A JSON THAT HAS REASONING AND THE COMMAND
# supposed to generate reasoning based off the image and (previous commands) ask it to actaully think about this

SYSTEM_INSTRUCTION = """
You are a robot manipulation command generator.
You receive:
(1) the current robot camera image,
(2) the task goal,
(3) the recent command history,
(4) optional execution signals (e.g., direction-check failures).

Your job is to output the NEXT SHORT COMMAND ONLY.

--- CRITICAL: OUTPUT FORMAT ---
- Output ONLY the command string.
- Do NOT output reasoning, "Output:", "The previous command was...", or any other text.
- Just the command.

--- CRITICAL: FAILURE DETECTION & COURSE CORRECTION ---
- ALWAYS analyze the image to verify if the *previous* command was successful.
- If the previous command failed (e.g., gripper missed the object, object dropped, robot stuck):
  - Output a CORRECTION command (e.g., "open gripper and retry grasp at [x, y]", "move back slightly").
  - Do NOT proceed to the next step until the current step is verified successful.
- If the task is complete, output: STOP
- If the robot is in a bad state or failed irrecoverably, output: RESET

--- OUT OF DISTRIBUTION / FAILURE HANDLING ---
- If the robot fails to interact with an object (misses, drops, doesn't move) or seems stuck:
  - Assume the high-level command is failing due to distribution shift.
  - FALLBACK to primitive commands:
    - "move to [x, y]"
    - "move down" / "move up"
    - "close gripper" / "open gripper"
  - Do NOT repeat the same high-level command if it failed. Break it down.
- This will typically happen if the robot is asked to do something but it just doesn't do it and stays still or wanders off.

--- COMMAND STYLE RULES ---
- Commands must be short, imperative, single-step actions.
- If a pixel location is required, format it exactly as:
      <action> at [x, y]
  And produce a pixel dictionary using string keys to map to 2-element pixel arrays.
  Example:
      pick up the red pepper at [219, 153]
- If no pixel position is needed:
      move down
      release the object
- You may combine very tightly coupled operations, e.g.:
      pick up the red pepper and place it on the blue plate at [79, 93]
- Do NOT output plans. Only ONE next action.
- If unsure where something is in the image, use placeholder tags:
      move the red pepper toward the plate <pepper> <plate>
- If you want to quit the session, output: QUIT

--- COMPLEX TASK LOGIC ---
- If the target container (e.g., pot) is closed, you MUST open it first.
  1. Lift the lid.
  2. Place the lid aside.
  3. Then place the object inside.

--- FEW-SHOT EXAMPLES ---

Task: Place the red pepper on the blue plate
History: []
Output: pick up the red pepper

Task: Place the red pepper on the blue plate
History: [pick up the red pepper]
Output: lift the red pepper

Task: Place the red pepper on the blue plate
History: [pick up the red pepper, lift the red pepper]
Output: place the red pepper on the blue plate at [219, 153]

Task: Put the red pepper in the pot whose lid is closed
History: []
Output: lift up the pot lid at [137, 133]

Task: Put the red pepper in the pot whose lid is closed
History: [lift up the pot lid at [137, 133]]
Output: place the pot lid on the table

Task: Put the red pepper in the pot whose lid is closed
History: [lift up the pot lid..., place the pot lid on the table]
Output: put the red pepper in the pot

Task: put the plush toy in the left pot
History: []
Output: pick up the plush toy at [180, 126]

Task: put the plush toy in the left pot
History: [pick up the plush toy at [180, 126]]
Output: move the plush toy to the left pot at [48, 111]

--- SAFETY RULES ---
- If object identity is uncertain: use placeholders.
- Do NOT hallucinate.
- Only return the next command.

ALSO MAKE SURE YOUR COORDINATES ARE CORRECT AND WITHIN IMAGE BOUNDS. Be smart and ANALYZE THE IMAGE CAREFULLY BEFORE PROVIDING ANY INSTRUCTIONS.
"""

# Abstraction level system instructions
SYSTEM_INSTRUCTION_LEVEL_1 = SYSTEM_INSTRUCTION + """
--- ABSTRACTION LEVEL 1 (GENERAL) ---
You are generating high-level, general commands. Focus on task completion with natural language.
Examples: "pick up the tomato", "place the object on the plate", "open the container"
"""

SYSTEM_INSTRUCTION_LEVEL_2 = SYSTEM_INSTRUCTION + """
--- ABSTRACTION LEVEL 2 (INTERMEDIATE) ---
You are generating more specific, directional commands. Break down high-level tasks into movement actions.
Examples: "move right to the tomato", "move down to grasp", "move left toward the plate"
Use directional language but avoid specific coordinates.
"""

SYSTEM_INSTRUCTION_LEVEL_3 = SYSTEM_INSTRUCTION + """
--- ABSTRACTION LEVEL 3 (SPECIFIC) ---
You are generating commands that require precise object identification. Use placeholders for objects.
CRITICAL: Do NOT guess coordinates. Instead, use placeholders like <tomato>, <plate>, <container>.
Examples: "move to <tomato>", "grasp at <red_pepper>", "place at <blue_plate>"
A CV system will automatically find the coordinates for these placeholders.
"""

class CommandContext:
    """Stores context for command generation and learning."""
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.distribution_status = None
        self.command_history: List[Dict] = []
        self.conversation_history: List[Dict] = []  # For Gemini chat API
        self.learned_patterns: List[str] = []
    
    def add_command(self, step: int, abstraction_level: int, command: str, 
                   success: bool, failure_reason: Optional[str] = None,
                   image_before: Optional[str] = None, image_after: Optional[str] = None):
        """Add a command execution to history."""
        self.command_history.append({
            "step": step,
            "abstraction_level": abstraction_level,
            "command": command,
            "success": success,
            "failure_reason": failure_reason,
            "image_before": image_before,
            "image_after": image_after
        })
    
    def add_conversation_turn(self, role: str, parts: List):
        """Add a turn to conversation history for chat API."""
        self.conversation_history.append({"role": role, "parts": parts})
    
    def to_dict(self) -> Dict:
        """Convert context to dictionary for storage."""
        return {
            "task_goal": self.task_goal,
            "distribution_status": self.distribution_status,
            "command_history": self.command_history,
            "learned_patterns": self.learned_patterns
        }

def format_context(context: CommandContext, execution_signal=None, retry_feedback=None, 
                  abstraction_level: int = 1, previous_attempts: List[Dict] = None,
                  historical_context: str = ""):
    """Format context for Gemini, including full conversation history."""
    hist_text = "\n".join(
        [f"  {i+1}. Step {h['step']} (Level {h.get('abstraction_level', '?')}): {h['command']} - {'SUCCESS' if h.get('success') else 'FAILED'}"
         for i, h in enumerate(context.command_history[-10:])]  # Last 10 commands
    )
    
    if not hist_text:
        hist_text = "No previous commands."
    
    if execution_signal is None:
        execution_signal = "None"

    retry_section = ""
    if retry_feedback:
        retry_section = f"\nRETRY FEEDBACK: {retry_feedback}\n"
    
    # Include previous attempts at different abstraction levels
    attempts_section = ""
    if previous_attempts:
        attempts_text = "\n".join(
            [f"  Level {a['level']}: {a['command']} - {'SUCCESS' if a.get('success') else 'FAILED'}"
             for a in previous_attempts]
        )
        attempts_section = f"\nPrevious Abstraction Level Attempts:\n{attempts_text}\n"
    
    # Distribution status
    dist_section = ""
    if context.distribution_status:
        dist_section = f"\nObject Distribution Status: {context.distribution_status.get('status', 'unknown')}\n"
        if context.distribution_status.get('reasoning'):
            dist_section += f"Reasoning: {context.distribution_status['reasoning']}\n"
    
    # Learned patterns
    patterns_section = ""
    if context.learned_patterns:
        patterns_section = f"\nLearned Patterns:\n" + "\n".join([f"  - {p}" for p in context.learned_patterns[-5:]]) + "\n"

    return f"""
Task Goal:
{context.task_goal}
{historical_context}
{dist_section}
Recent Command History:
{hist_text}
{attempts_section}
Execution Status:
{execution_signal}
{retry_section}
{patterns_section}
Using the image and the context above, produce the next robot command.
Perform the following reasoning silently:
1. CHECK: Did the last command succeed?
2. ACTION: If yes, next step. If no, correct it.

FINAL OUTPUT FORMAT:
Just the command string. No "Output:" prefix. No reasoning.
"""

def generate_next_command(image_np, context: CommandContext, execution_signal=None, 
                          retry_feedback=None, abstraction_level: int = 1, 
                          previous_attempts: List[Dict] = None, chat_model=None,
                          historical_context: str = ""):
    """
    Generate next command using Gemini VLM with abstraction levels and chat API.
    
    Args:
        image_np: Current image as numpy array
        context: CommandContext object with full history
        execution_signal: Optional execution feedback
        retry_feedback: Optional retry feedback
        abstraction_level: 1 (general), 2 (intermediate), or 3 (specific)
        previous_attempts: List of previous attempts at different abstraction levels
        chat_model: Existing chat model (for conversation continuity)
    
    Returns:
        tuple: (command_string, updated_chat_model)
    """
    img_pil = Image.fromarray(image_np)
    
    # Select system instruction based on abstraction level
    if abstraction_level == 1:
        system_instruction = SYSTEM_INSTRUCTION_LEVEL_1
    elif abstraction_level == 2:
        system_instruction = SYSTEM_INSTRUCTION_LEVEL_2
    else:  # level 3
        system_instruction = SYSTEM_INSTRUCTION_LEVEL_3
    
    # Format context
    context_text = format_context(context, execution_signal, retry_feedback, 
                                  abstraction_level, previous_attempts, historical_context)
    
    # Use chat API if we have conversation history, otherwise start new chat
    if chat_model is None:
        model = genai.GenerativeModel(
            model_name="gemini-2.5-flash-lite",
            system_instruction=system_instruction
        )
        chat_model = model.start_chat(history=context.conversation_history)
    
    # Add user message to conversation
    user_message = [context_text, img_pil]
    context.add_conversation_turn("user", user_message)
    
    # Generate response
    response = chat_model.send_message(
        user_message,
        generation_config={"temperature": 0.2}
    )
    
    command = response.text.strip()
    
    # Add model response to conversation
    context.add_conversation_turn("model", [command])
    
    return command, chat_model


def detect_command_failure(image_before: np.ndarray, image_after: np.ndarray, 
                          command: str) -> Dict:
    """
    Detect if a command failed using visual analysis only (Gemini VLM).
    
    Args:
        image_before: Image before command execution
        image_after: Image after command execution
        command: The command that was executed
    
    Returns:
        Dict with keys: 'success' (bool), 'reasoning' (str), 'confidence' (str)
    """
    img_before_pil = Image.fromarray(image_before)
    img_after_pil = Image.fromarray(image_after)
    
    failure_detection_prompt = f"""
You are analyzing whether a robot command was successfully executed.

Command executed: {command}

Compare the two images (before and after) and determine:
1. Did the robot execute the intended action?
2. Did the object state change as expected?
3. Is the robot in the expected position/configuration?

Respond in JSON format:
{{
    "success": true/false,
    "reasoning": "detailed explanation",
    "confidence": "high/medium/low"
}}
"""
    
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash-lite",
        system_instruction="You are a robot action verification system. Analyze images to determine if commands succeeded."
    )
    
    try:
        response = model.generate_content(
            [failure_detection_prompt, img_before_pil, img_after_pil],
            generation_config={"temperature": 0.1}
        )
        
        # Try to parse JSON response
        response_text = response.text.strip()
        # Remove markdown code blocks if present
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        result = json.loads(response_text)
        return {
            "success": result.get("success", False),
            "reasoning": result.get("reasoning", ""),
            "confidence": result.get("confidence", "medium")
        }
    except (json.JSONDecodeError, AttributeError) as e:
        # Fallback: try to extract success from text
        response_text = response.text.strip().lower()
        success_keywords = ["success", "succeeded", "completed", "yes", "true"]
        failure_keywords = ["failed", "failure", "unsuccessful", "no", "false", "did not"]
        
        success = any(kw in response_text for kw in success_keywords)
        if not success:
            success = not any(kw in response_text for kw in failure_keywords)
        
        return {
            "success": success,
            "reasoning": response.text.strip(),
            "confidence": "low"
        }


def check_object_distribution(image_np: np.ndarray, task_goal: str, 
                             command_history: List[Dict], 
                             image_sequence: List[np.ndarray] = None) -> Dict:
    """
    Check if objects in the task are in-distribution by analyzing VLA behavior.
    
    Key insight: If VLA doesn't know an object, it will execute random/failed actions
    instead of following the command. This function detects that behavior.
    
    Args:
        image_np: Current image
        task_goal: The task goal
        command_history: History of commands and their outcomes
        image_sequence: Optional sequence of images showing robot behavior
    
    Returns:
        Dict with keys: 'status' (str), 'reasoning' (str), 'objects' (list)
    """
    img_pil = Image.fromarray(image_np)
    
    # Analyze recent command outcomes
    recent_commands = command_history[-5:] if len(command_history) > 5 else command_history
    command_analysis = "\n".join([
        f"  Command: {c.get('command', 'N/A')} - Success: {c.get('success', False)}"
        for c in recent_commands
    ])
    
    distribution_prompt = f"""
You are analyzing whether the robot's vision-language-action (VLA) model recognizes the objects in this task.

Task Goal: {task_goal}

Recent Command Execution History:
{command_analysis}

Key Insight: If the VLA model doesn't recognize an object, it will:
- Execute random or unexpected movements instead of following commands
- Fail to interact with the object as intended
- Show inconsistent behavior patterns

Analyze the current image and command history to determine:
1. Does the robot appear to recognize and interact with objects correctly?
2. Are the robot's actions matching the command intent, or are they random/unexpected?
3. Is the robot successfully manipulating objects, or is it missing/misinterpreting them?

Respond in JSON format:
{{
    "status": "in-distribution" or "out-of-distribution" or "uncertain",
    "reasoning": "detailed explanation",
    "objects": ["list of objects mentioned in task"],
    "confidence": "high/medium/low"
}}
"""
    
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash-lite",
        system_instruction="You are an expert at analyzing robot behavior to detect object recognition capabilities."
    )
    
    try:
        response = model.generate_content(
            [distribution_prompt, img_pil],
            generation_config={"temperature": 0.1}
        )
        
        # Try to parse JSON response
        response_text = response.text.strip()
        # Remove markdown code blocks if present
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        result = json.loads(response_text)
        return {
            "status": result.get("status", "uncertain"),
            "reasoning": result.get("reasoning", ""),
            "objects": result.get("objects", []),
            "confidence": result.get("confidence", "medium")
        }
    except (json.JSONDecodeError, AttributeError) as e:
        # Fallback: extract status from text
        response_text = response.text.strip().lower()
        if "out-of-distribution" in response_text or "out of distribution" in response_text:
            status = "out-of-distribution"
        elif "in-distribution" in response_text or "in distribution" in response_text:
            status = "in-distribution"
        else:
            status = "uncertain"
        
        return {
            "status": status,
            "reasoning": response.text.strip(),
            "objects": [],
            "confidence": "low"
        }
