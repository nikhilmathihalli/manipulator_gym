"""
This script to eval OpenVLA model on bridge data robot setup.
"""

from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image

import os
import torch
import time
import peft
import numpy as np
from absl import app, flags, logging
import cv2
import re
import matplotlib.pyplot as plt
from tqdm import tqdm
import requests
import json_numpy, json
import datetime
json_numpy.patch()

from manipulator_gym.manipulator_env import ManipulatorEnv
from manipulator_gym.interfaces.interface_service import ActionClientInterface
from manipulator_gym.utils.gym_wrappers import ClipActionBoxBoundary, ConvertState2Proprio, ResizeObsImageWrapper

from prismatic.models import load, load_vla
import signal
import logging

class DelayedKeyboardInterrupt:

    def __enter__(self):
        self.signal_received = False
        self.old_handler = signal.signal(signal.SIGINT, self.handler)
                
    def handler(self, sig, frame):
        self.signal_received = (sig, frame)
        logging.debug('SIGINT received. Delaying KeyboardInterrupt.')
    
    def __exit__(self, type, value, traceback):
        signal.signal(signal.SIGINT, self.old_handler)
        if self.signal_received:
            self.old_handler(*self.signal_received)

FLAGS = flags.FLAGS
flags.DEFINE_string("ip", "localhost", "IP address of the robot server.")
flags.DEFINE_integer("port", 5556, "Port of the manipulator server.")
flags.DEFINE_bool("show_img", False, "Whether to visualize the images or not.")
# flags.DEFINE_string(
#     "text_cond", "put the banana on the plate", "Language prompt for the task."
# )
flags.DEFINE_string("lora_adapter_dir", None, "Path to the LORA adapter directory.")
flags.DEFINE_bool("clip_actions", False, "Clip actions to 0.02")
flags.DEFINE_bool("actions_only", False, "Should the policy directly predict actions?")
flags.DEFINE_bool("use_hf_prompt", False, "Use the Huggingface server.")
flags.DEFINE_integer("sticky_gripper_steps", 0, "If the gripper opens/closes, how many steps to wait before it can do so again.")
flags.DEFINE_bool("use_policy_server", True, "Use the policy server.")
flags.DEFINE_string("host", "0.0.0.0", "Host for the policy server.")
flags.DEFINE_integer("local_port", 8000, "Port for the policy server.")
flags.DEFINE_bool("use_reasoning", False, "Use reasoning or not.")
flags.DEFINE_string(
    "dataset_stats",
    "bridge_orig",
    "Path to the dataset stats json file, default to brige_orig.",
)
flags.DEFINE_string(
    "path_to_rollouts_dir",
    "./rollouts",
    "Path to where rollouts are saved.",
)
# Example lora_adapter_dir: "adapter-tmp/openvla-7b+serl_demos+b4+lr-2e-05+lora-r32+dropout-0.0+q-4bit/"


# np decimal printout to 2 decimal places
np.set_printoptions(precision=2, suppress=True)
device = "cuda:0"

def get_prompt(env):
    prompt = input("Enter prompt. Use <...> to denote placeholders.")

    return prompt


def main(_):
    interface = ActionClientInterface(host=FLAGS.ip, port=FLAGS.port)
    env = ManipulatorEnv(
        manipulator_interface=interface,
        # manipulator_interface=ManipulatorInterface(), # for testing
    )  # default doesn't use wrist cam
    # NOTE: using the kitchen sink setup boundary of https://github.com/simpler-env/SimplerEnv
    env = ClipActionBoxBoundary(
        env, workspace_boundary=[[-float('inf'), -float('inf'), -float('inf')], [float('inf'), float('inf'), float('inf')]]
    )
    env = ConvertState2Proprio(env)
    env = ResizeObsImageWrapper(
        env, resize_size={"image_primary": (256, 256)}
    )

    if not FLAGS.use_policy_server:
        raise NotImplementedError

    # Load Dataset Statistics from Disk (if passing a path to a fine-tuned model)
    unnorm_key = FLAGS.dataset_stats
    # if ".json" in FLAGS.dataset_stats:
    #     assert (
    #         "dataset_statistics.json" in FLAGS.dataset_stats
    #     ), "Please provide the correct dataset statistics file."
    #     path = os.path.expanduser(FLAGS.dataset_stats)
    #     print(f"Loading custom dataset statistics .json from: {path}")

    #     with open(path, "r") as f:
    #         vla.norm_stats = json.load(f)

    #         # assume only one key in the .json file and gets the key
    #         dataset_names = vla.norm_stats.keys()
    #         assert (
    #             len(dataset_names) == 1
    #         ), "Only one dataset name should be in the .json file."
    #         unnorm_key = list(dataset_names)[0]

    print(f"Un-normalization key: {unnorm_key}")

    # format the prompt
    # prompt = f"In: What action should the robot take to {FLAGS.text_cond}?\nOut:"
    # print(prompt)

    prompt = ""
    for i in range(100):
        obs, info = env.reset()

        episode_return = 0.0
        
        image = obs["image_primary"]

        cv2.destroyAllWindows()
        
        if len(prompt) == 0:
            new_prompt = ""
            while len(new_prompt) == 0:
                new_prompt = get_prompt(env)
            prompt = new_prompt
        else:
            new_prompt = get_prompt(env)
            if len(new_prompt) > 0:
                prompt = new_prompt
            else:
                print(f"New prompt is empty, using old prompt: {prompt}")        


        print(f"Got prompt: {prompt}")
        obs, info = env.reset()

        # running rollouts
        images = []
        reasonings = {}

        past_eval_time = time.time()

        prev_gripper_state = 1.
        sticky_count = 0
        for t in tqdm(range(100)):
            try:   
                start_time = time.time()

                image = obs["image_primary"]
                
                # if FLAGS.show_img:
                #     image_bgr = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)  # convert to RGB
                    
                #     cv2.imshow("image", image_bgr)
                #     if cv2.waitKey(10) & 0xFF == ord("r"):
                #         break

                if FLAGS.use_policy_server:
                    # prompt = f"A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: What action should the robot take to {instruction}? ASSISTANT:"

                    # Below prompt is used for base OpenVLA, as downloaded from Huggingface
                    # prompt = f"In: What action should the robot take to {instruction}?\nOut:"

                    print("sending image to VLA")
                    print(f"Timestep {t} at {datetime.datetime.now()}")
                    url = f"http://{FLAGS.host}:{FLAGS.local_port}/act"

                    with DelayedKeyboardInterrupt():
                        if FLAGS.use_hf_prompt:
                            instruction = f"A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: What action should the robot take to {prompt}? ASSISTANT: "
                            if FLAGS.use_reasoning: # use reasoning + hf
                                instruction += "TASK:"
                            else:
                                instruction += "ACTION: "
                        elif FLAGS.use_reasoning:
                            raise NotImplementedError("Reasoning not yet implemented for this case.")
                        else:
                            # instruction = f"In: {prompt.lower()}.\nOut: 1. ACTION:"
                            instruction = prompt
                        output = requests.post(
                            url,
                            json={
                                    "image": json_numpy.dumps(np.array(image, dtype=np.uint8)), 
                                    "instruction": instruction,
                                    "unnorm_key": "bridge_orig",
                                    "actions_only": FLAGS.actions_only,
                                    "return_ids": False,
                                    "timestep": t,
                                }
                        ).json()

                    json_output = json.loads(output)
                    action = json_output["action"]
                    print(prompt)
                    print(f"Action: {action}, {type(action)}")

                    if "generated" in json_output.keys():
                        reasoning = json_output["generated"]
                        print(f"Reasoning: {reasoning}")
                        reasonings[str(t)] = reasoning

                    if FLAGS.show_img:
                        # convert to RGB
                        resized_pil_image = Image.fromarray(image).resize((512, 512))
                        image_bgr = cv2.cvtColor(np.array(resized_pil_image).copy(), cv2.COLOR_RGB2BGR)

                        try:
                            bboxes = reasoning.split("VISIBLE OBJECTS:")[1].split("ACTION")[0].strip().split("],")

                            for bbox in bboxes:
                                bbox += "]"
                                bbox_name = bbox.split("[")[0].strip()
                                # Extract the coordinates from the string using regex
                                # bboxes are formatted as "name [x1, y1, x2, y2]"
                                coords = re.findall(r'\d+', bbox)
                                coords = list(map(int, coords))
                                # Convert the coordinates to a tuple of integers
                                coords = np.array(coords) * 2

                                # Draw the bounding box on the image
                                cv2.rectangle(image_bgr, (coords[0], coords[1]), (coords[2], coords[3]), (255, 255, 255), 1)
                                # Add the label above the bounding box
                                cv2.putText(image_bgr, bbox_name, (coords[0], coords[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        except:
                            print("No bounding boxes found in reasoning.")
                    
                        cv2.imshow("image", image_bgr)
                        if cv2.waitKey(10) & 0xFF == ord("r"):
                            break

                    action = np.array(action)

                else:
                    raise NotImplementedError
                
                pil_image = Image.fromarray(image)
                images.append(pil_image)

                
                

                # TODO: Remove when using action chunking
                assert (
                    len(action) == 7
                ), f"Action size should be in x, y, z, rx, ry, rz, gripper"

                print("--- VLA inference took %s seconds ---" % (time.time() - start_time))
                print(f" Step {i}: performing action: {action}")

                if FLAGS.clip_actions:
                    action[:6] = np.clip(action[:6], -0.03, 0.03)
                    # TODO: Remove when debugging
                    action[3:6] = np.clip(action[3:6], -0.01, 0.01)
                    print(f"Clipped action: {action}")


                if sticky_count > 0:
                    action[6] = prev_gripper_state
                    sticky_count -= 1
                    print(f"Sticky gripper, count: {sticky_count}")
                if action[6] != prev_gripper_state:
                    sticky_count = FLAGS.sticky_gripper_steps
                    print(f"Gripper state changed, setting sticky count to {sticky_count}")
                    
                prev_gripper_state = action[6]


                # step env -- info contains full "chunk" of observations for logging
                # obs only contains observation for final step of chunk
                obs, reward, done, trunc, info = env.step(action)
                
                time.sleep(0.5)

                episode_return += reward

                if done:
                    print("Episode ended with timeout.")
                    break

            except KeyboardInterrupt:
                if FLAGS.use_policy_server:
                    # Run again
                    output = requests.post(
                        url,
                        json={
                                "image": json_numpy.dumps(np.array(image, dtype=np.uint8)), 
                                "instruction": prompt,
                                "unnorm_key": "bridge_orig",
                            }
                    ).json()

                cv2.destroyAllWindows()
                print("Episode ended with keyboard.")
                break
                
        print(f"Episode return: {episode_return}")
        save = input("Save rollout? Type n to not save, anything else to save.")

        if save != "n":
            obs, info = env.reset()

            # Save the rollout
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            rollout_dir = os.path.join(FLAGS.path_to_rollouts_dir, f"{prompt.replace(' ', '_')}-{timestamp}")
            
            print(f"Saving rollout to {rollout_dir}")

            timestamp = time.strftime("%Y%m%d-%H%M%S")
            os.makedirs(os.path.join(rollout_dir, "images"), exist_ok=True)
            for i, image in enumerate(images):
                image.save(os.path.join(FLAGS.path_to_rollouts_dir, f"{prompt.replace(' ', '_')}-{timestamp}", "images", f"{i}.png"))

            with open(os.path.join(rollout_dir, "reasoning.json"), "w") as f:
                json.dump(reasonings, f)

            

if __name__ == "__main__":
    app.run(main)
