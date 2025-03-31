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

class PolicyServer:
    def __init__(self, device="cuda"):
        self.device = device
        print("Loading VLA model...")

        self.use_fast = True
        if self.use_fast:
            # Chunked policy
            # policy_path = "/home/will/Research/steerable-vla/models/prism-dinosiglip-224px+mx-bridge+n1+b32+x7--saturn_bridge_FAST_8/checkpoints/step-060000-epoch-07-loss=0.1204.pt"
            policy_path = "/home/will/Research/steerable-vla/models/prism-dinosiglip-224px+mx-bridge+n1+b32+x7--saturn_bridge_FAST_8/checkpoints/step-100000-epoch-11-loss=0.1026.pt"
        else:
            # Unchunked policy
            policy_path = "/home/will/Research/steerable-vla/models/prism-dinosiglip-224px+mx-bridge+n1+b32+x7--saturn_bridge/checkpoints/step-060000-epoch-07-loss=0.0638.pt"
            # policy_path = "/home/will/Research/steerable-vla/models/prism-dinosiglip-224px+mx-bridge+n1+b32+x7--saturn_bridge/checkpoints/step-080000-epoch-09-loss=0.0506.pt"

        self.vla = load_vla(
            policy_path,
            hf_token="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",
            load_for_training=False,
            num_extra_tokens=2048 if self.use_fast else 0,
        ).to(device, dtype=torch.bfloat16)

        if self.use_fast:
            start_action_id = self.vla.llm_backbone.tokenizer.get_vocab()["<|extra_0|>"]
            print("Start action ID:", start_action_id)

            action_norm_stats = self.vla.get_action_stats("bridge_orig")
            mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
            action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])

            print(action_norm_stats)
            print(mask)
            print("Action high:", action_high)
            print("Action low:", action_low)



    def predict_action(self, payload: Dict[str, Any]) -> str:
        try:
            # payload = json.loads(payload)

            # Parse payload components
            image, instruction = json_numpy.loads(payload["image"]), payload["instruction"]

            if type(image) != Image:
                image = Image.fromarray(image)

            unnorm_key = payload.get("unnorm_key", None)

            # Run VLA Inference
            action = self.vla.predict_action(
                image, instruction, unnorm_key=unnorm_key, 
                do_sample=False, use_fast=self.use_fast, 
                max_new_tokens=8*7 if self.use_fast else 8,
                add_space_in_output=not self.use_fast
                                             )
            
            if type(action) == tuple and len(action) == 2:
                action, generated_ids = action
                return JSONResponse(json_numpy.dumps({"action": action, "generated_ids": generated_ids}))
            else:
                return JSONResponse(json_numpy.dumps({"action": action}))
        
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