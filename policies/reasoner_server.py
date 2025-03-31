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
from policies.utils import *
from prismatic.models import load, load_vla

class PolicyServer:
    def __init__(self, device="cuda"):
        self.device = device
        print("Loading VLA model...")
        reasoner_path = "/home/will/Research/steerable-vla/models/prism-dinosiglip-224px+mx-bridge+n1+b32+x7--saturn_bridge_reasoner/checkpoints/step-080000-epoch-09-loss=0.0408.pt"
        self.vla = load_vla(
            reasoner_path,
            hf_token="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",
            load_for_training=False,
        ).to(device, dtype=torch.bfloat16)

    def predict_rationale(self, payload: Dict[str, Any]) -> str:
        try:
            # payload = json.loads(payload)

            # Parse payload components
            image, instruction = json_numpy.loads(payload["image"]), payload["instruction"]

            if type(image) != Image:
                image = Image.fromarray(image)

            unnorm_key = payload.get("unnorm_key", None)
            produce_rationale = payload.get("unnorm_key", True)

            if produce_rationale:
                prompt_text = f"In: {instruction.lower()}.\nOut: RATIONALE:"
            else:
                prompt_text = f"In: {instruction.lower()}.\nOut: ACTION:"

            # Run VLA Inference
            action, generated_ids = self.vla.predict_rationale(
                image, prompt_text=prompt_text, unnorm_key=unnorm_key, 
                do_sample=False, add_space_in_output=False, max_new_tokens=400,
            )
            generated_text = self.vla.llm_backbone.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            rationale_dict = extract_reasoning_components(generated_text)

            return JSONResponse(json_numpy.dumps({"action": action, "generations": rationale_dict}))
        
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
        self.app.post("/act")(self.predict_rationale)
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