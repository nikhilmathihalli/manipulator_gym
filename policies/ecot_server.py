import os

import json_numpy

json_numpy.patch()

import json
import logging
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import draccus
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import argparse
from prismatic.models import load, load_vla

from transformers import LlamaTokenizerFast
from transformers.models.qwen2.tokenization_qwen2_fast import Qwen2TokenizerFast

from prismatic.models.vlms.prismatic import PrismaticVLM
from prismatic.overwatch import initialize_overwatch
from prismatic.vla.action_tokenizer import ActionTokenizer

parser = argparse.ArgumentParser()
parser.add_argument('--host', default="0.0.0.0", type=str)
parser.add_argument('--device', default="cuda:0", type=str)
parser.add_argument('--port', default=8000, type=int)
parser.add_argument('--force-reasoning', action='store_true', help='Force reasoning')
parser.add_argument('--force-action', action='store_true', help='Force action')
args = parser.parse_args()

def vla_predict_action(
        self, image, instruction: str, unnorm_key = None, max_new_tokens=20, enforce_cot=False, **kwargs: str
    ) -> np.ndarray:
        """
        Core function for VLA inference; maps input image and task instruction to continuous action (de-tokenizes).

        @param image: PIL Image as [height, width, 3]
        @param instruction: Task instruction string
        @param unnorm_key: Optional dataset name for retrieving un-normalizing statistics; if None, checks that model
                           was trained only on a single dataset, and retrieves those statistics.

        @return Unnormalized (continuous) action vector --> end-effector deltas.
        """
        image_transform, tokenizer = self.vision_backbone.get_image_transform(), self.llm_backbone.tokenizer

        instruction = instruction.lower().strip()
        # if not instruction.endswith("."):
        #     instruction += "."

        # Build VLA Prompt
        prompt_builder = self.get_prompt_builder()
        prompt_builder.add_turn(role="human", message=f"{instruction.lower()}")
        prompt_text = prompt_builder.get_prompt()

        # Prepare Inputs
        input_ids = tokenizer(prompt_text, truncation=True, return_tensors="pt").input_ids.to(self.device)
        if isinstance(tokenizer, LlamaTokenizerFast):
            # If the special empty token ('') does not already appear after the colon (':') token in the prompt
            # (after "OUT:" or "ASSISTANT:"), insert it to match the inputs seen at training time
            if not torch.all(input_ids[:, -1] == 29871):
                input_ids = torch.cat(
                    (input_ids, torch.unsqueeze(torch.Tensor([29871]).long(), dim=0).to(input_ids.device)), dim=1
                )
        elif isinstance(tokenizer, Qwen2TokenizerFast):
            # do nothing here. I think...
            pass
        else:
            raise ValueError(f"Unsupported `tokenizer` type = {type(tokenizer)}")

        # Preprocess Image
        pixel_values = image_transform(image)
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values[None, ...].to(self.device)
        elif isinstance(pixel_values, dict):
            pixel_values = {k: v[None, ...].to(self.device) for k, v in pixel_values.items()}
        else:
            raise ValueError(f"Unsupported `pixel_values` type = {type(pixel_values)}")

        # Invoke super().generate --> taps into `GenerationMixin` which (redirects) to `forward()`
        autocast_dtype = self.llm_backbone.half_precision_dtype
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=self.enable_mixed_precision_training):
            # fmt: off
            generated_ids = super(PrismaticVLM, self).generate(
                input_ids=input_ids,                            # Shape: [1, seq]
                pixel_values=pixel_values,                      # Shape: [1, (opt T,) 3, res, res] or Dict[str, ...]
                max_new_tokens=max_new_tokens,
                **kwargs
            )
            # fmt: on

        # Extract predicted action tokens and translate into (normalized) continuous actions
        predicted_action_token_ids = generated_ids[0]
        predicted_action_token_ids = predicted_action_token_ids[predicted_action_token_ids > self.action_tokenizer.action_token_begin_idx]
        normalized_actions = self.action_tokenizer.decode_token_ids_to_actions(predicted_action_token_ids.cpu().numpy())

        # Un-normalize Actions
        action_norm_stats = self.get_action_stats(unnorm_key)
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )

        return actions, generated_ids

class PolicyServer:
    def __init__(self, device="cuda", force_reasoning=False, force_action=False):
        self.force_reasoning = force_reasoning
        self.force_action = force_action
        self.device = device
        print("Loading VLA model...")
        
        # Bad ECoT weights
        # policy_path = "/home/will/Research/steerable-vla/ecot_extension_models/prism-dinosiglip-224px+mx-bridge+n1+b32+x7--saturn_bridge/checkpoints/step-080000-epoch-09-loss=0.1831.pt"
        
        # OpenVLA baseline
        policy_path = "/home/will/Research/steerable-vla/ecot_extension_models/prism-dinosiglip-224px+mx-bridge+n1+b32+x7--saturn_bridge_openvla_baseline/checkpoints/step-080000-epoch-09-loss=0.1000.pt"
        
        self.vla = load_vla(
            policy_path,
            hf_token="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",
            load_for_training=False,
        ).to(device, dtype=torch.bfloat16)

    def predict_action(self, payload: Dict[str, Any]) -> str:
        try:
            # payload = json.loads(payload)

            # Parse payload components
            image, instruction = json_numpy.loads(payload["image"]), payload["instruction"]

            if type(image) != Image:
                image = Image.fromarray(image)

            unnorm_key = payload.get("unnorm_key", None)

            # Run VLA Inference
            if self.force_action:
                enforce_cot = "1. ACTION: "
                def prefix_fn(batch_id, input_ids):
                    return list(range(
                        self.vla.action_tokenizer.action_token_begin_idx + 1,
                        self.vla.action_tokenizer.action_token_end_idx
                    )) + [2]
            elif self.force_reasoning:
                raise NotImplementedError("Force reasoning is not implemented yet.")
            else:
                enforce_cot = False
                prefix_fn = None

            action, generated_ids = vla_predict_action(
                self.vla,
                image, instruction, unnorm_key=unnorm_key, 
                do_sample=False, enforce_cot=enforce_cot,
                max_new_tokens=500, prefix_allowed_tokens_fn=prefix_fn
            )
            generated_text = self.vla.llm_backbone.tokenizer.decode(generated_ids[0], skip_special_tokens=True)

            return JSONResponse(json_numpy.dumps({"action": action, "generated": generated_text}))
        
        except:  # noqa: E722
            logging.error(traceback.format_exc())
            logging.warning(
                "Your request threw an error; make sure your request complies with the expected format:\n"
                "{'image': np.ndarray, 'instruction': str}\n"
                "You can optionally an `unnorm_key: str` to specific the dataset statistics you want to use for "
                "de-normalizing the output actions."
            )
            return "error"

    def run(self, host: str = "0.0.0.0", port: int = 8000) -> None:
        self.app = FastAPI()
        self.app.post("/act")(self.predict_action)
        uvicorn.run(self.app, host=host, port=port)


def deploy(args) -> None:
    server = PolicyServer(args.device, args.force_reasoning, args.force_action)
    server.run(args.host, port=args.port)

if __name__ == "__main__":
    deploy(args)