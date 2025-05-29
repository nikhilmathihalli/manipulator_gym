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

from transformers import AutoModelForVision2Seq, AutoProcessor

class PolicyServer:
    def __init__(self, device="cuda"):
        self.device = device
        print("Loading VLA model...")
        
        path_to_hf = "Embodied-CoT/ecot-openvla-7b-bridge"
        self.processor = AutoProcessor.from_pretrained(path_to_hf, trust_remote_code=True)
        self.vla = AutoModelForVision2Seq.from_pretrained(path_to_hf, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)

    # def vla_predict_action(
    #     self, input_ids: Optional[torch.LongTensor] = None, unnorm_key: Optional[str] = None, **kwargs: str
    # ) -> np.ndarray:
    #     """Thin wrapper around .generate() that decodes predicted actions and unnormalizes them."""
    #     # If the special empty token ('') does not already appear after the colon (':') token in the prompt
    #     # (after "OUT:" or "ASSISTANT:"), insert it to match the inputs seen at training time
    #     if not torch.all(input_ids[:, -1] == 29871):
    #         input_ids = torch.cat(
    #             (input_ids, torch.unsqueeze(torch.Tensor([29871]).long(), dim=0).to(input_ids.device)), dim=1
    #         )

    #     # Run VLA inference
    #     generated_ids = self.vla.generate(input_ids, max_new_tokens=self.vla.get_action_dim(unnorm_key), **kwargs)

    #     # Extract predicted action tokens and translate into (normalized) continuous actions
    #     predicted_action_token_ids = generated_ids[0, -self.vla.get_action_dim(unnorm_key) :].cpu().numpy()
    #     discretized_actions = self.vla.vocab_size - predicted_action_token_ids
    #     discretized_actions = np.clip(discretized_actions - 1, a_min=0, a_max=self.vla.bin_centers.shape[0] - 1)
    #     normalized_actions = self.vla.bin_centers[discretized_actions]

    #     # Unnormalize actions
    #     action_norm_stats = self.vla.get_action_stats(unnorm_key)
    #     mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
    #     action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
    #     actions = np.where(
    #         mask,
    #         0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
    #         normalized_actions,
    #     )

    #     return actions, generated_ids


    def predict_action(self, payload: Dict[str, Any]) -> str:
        try:
            # payload = json.loads(payload)

            prefix_fn = None

            # Parse payload components
            image, instruction = json_numpy.loads(payload["image"]), payload["instruction"]

            # Actions only
            actions_only = payload.get("actions_only", False)
            if actions_only:
                def action_only_prefix_fn(batch_id, input_ids):
                    return list(range(
                        self.vla.vocab_size - 256,
                        self.vla.vocab_size + 1
                    )) + [2]
                
                prefix_fn = action_only_prefix_fn

            else:
                raise NotImplementedError("Only actions_only=True is supported for now.")

            if type(image) != Image:
                image = Image.fromarray(image)

            unnorm_key = payload.get("unnorm_key", None)

            # Run VLA Inference
            inputs = self.processor(instruction, image).to(self.device, dtype=torch.bfloat16)
            action, generated_ids = self.vla.predict_action(
                **inputs, unnorm_key=unnorm_key, do_sample=False,
                prefix_allowed_tokens_fn=prefix_fn, max_new_tokens=500
            )
            generated = self.processor.decode(generated_ids[0], skip_special_tokens=True)

            return JSONResponse(json_numpy.dumps({"action": action, "generated": generated}))
        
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
    server = PolicyServer(args.device)
    server.run(args.host, port=args.port)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default="0.0.0.0", type=str)
    parser.add_argument('--device', default="cuda:0", type=str)
    parser.add_argument('--port', default=8000, type=int)
    args = parser.parse_args()
    deploy(args)