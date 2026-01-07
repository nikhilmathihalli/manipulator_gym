"""
robot_command_planner.py
------------------------

A class that uses an LLM (GPT or Gemini) to break a natural-language
robot command into atomic, low-level robot actions.

Supports both text-only and multimodal (image + text) input.
"""

from typing import List, Dict, Literal, Optional
import json
from openai import OpenAI
import base64


class RobotCommandPlanner:
    def __init__(self, model: str = "gpt-5-vision", provider: Literal["gpt", "gemini"] = "gpt"):
        self.provider = provider
        self.model = model

        if provider == "gpt":
            self.client = OpenAI()
        elif provider == "gemini":
            import google.generativeai as genai
            genai.configure(api_key="YOUR_GEMINI_API_KEY")
            self.client = genai.GenerativeModel(model)
        else:
            raise ValueError("Provider must be 'gpt' or 'gemini'")

    def generate_subcommands(self, task: str, image_path: Optional[str] = None) -> List[Dict]:
        """Decompose a high-level robot instruction into subcommands.
        Optionally include a camera image for visual context.
        """

        prompt = f"""
        You are a robotics task planner for a physical robot with arms, camera, and gripper.
        Decompose the user's command into small, sequential low-level actions.

        Use these action types:
        - perception: identify or locate something
        - motion: move the robot arm or body
        - manipulation: pick up, place, or interact
        - wait: delay for stability
        - check: confirm via sensors or vision
        - interrupt: abort or emergency stop
        - correct: adjust course or retry

        Return JSON list of actions with fields: action, type, and reason.

        Example for "pick up the apple and put it on the table":
        [
          {{"action": "locate apple using camera", "type": "perception", "reason": "find apple's position"}},
          {{"action": "move arm to apple position", "type": "motion", "reason": "approach target"}},
          {{"action": "close gripper", "type": "manipulation", "reason": "grasp apple"}},
          {{"action": "lift arm slightly", "type": "motion", "reason": "avoid collision"}},
          {{"action": "locate table surface", "type": "perception", "reason": "find placement area"}},
          {{"action": "move arm above table", "type": "motion", "reason": "prepare to place"}},
          {{"action": "open gripper", "type": "manipulation", "reason": "release apple"}},
          {{"action": "retract arm", "type": "motion", "reason": "return to neutral position"}}
        ]

        User command: {task}
        """
        # IMPORTANT: need to make sure I also include the <> instructions in the prompt (right now it just instructs to break down text but not image)
        # 

        # ---- Handle GPT Provider ----
        if self.provider == "gpt":
            messages = [{"role": "system", "content": "You are a precise robotic task planner."}]
            content = [{"type": "text", "text": prompt}]

            if image_path:
                with open(image_path, "rb") as f:
                    img_b64 = base64.b64encode(f.read()).decode("utf-8")
                content.append({"type": "image", "image_data": img_b64})

            messages.append({"role": "user", "content": content})

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content

        # ---- Handle Gemini Provider ----
        else:
            if image_path:
                response = self.client.generate_content(
                    [prompt, {"mime_type": "image/jpeg", "data": open(image_path, "rb").read()}]
                )
            else:
                response = self.client.generate_content(prompt)

            raw = response.text

        # ---- Parse LLM Output ----
        try:
            plan = json.loads(raw)
        except json.JSONDecodeError:
            print("⚠️ Could not parse response, returning raw text.")
            return [{"action": raw, "type": "unknown", "reason": "LLM output unstructured"}]

        return plan


if __name__ == "__main__":
    planner = RobotCommandPlanner(model="gpt-5-vision", provider="gpt")

    task = "Pick up the red mug and place it on the counter."
    image_path = "camera_frame.jpg"  # image from robot camera

    plan = planner.generate_subcommands(task, image_path=image_path)
    print(json.dumps(plan, indent=2))
