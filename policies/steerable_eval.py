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
flags.DEFINE_bool("use_policy_server", True, "Use the policy server.")
flags.DEFINE_string("host", "0.0.0.0", "Host for the policy server.")
flags.DEFINE_integer("local_port", 8000, "Port for the policy server.")
flags.DEFINE_string(
    "dataset_stats",
    "bridge_orig",
    "Path to the dataset stats json file, default to brige_orig.",
)
flags.DEFINE_bool("use_fast", False, "Use FAST tokenizer.")
flags.DEFINE_integer("chunk_len", 4, "chunk length for FAST tokenizer")

flags.DEFINE_string(
    "path_to_rollouts_dir",
    "./rollouts",
    "Path to where rollouts are saved.",
)

# np decimal printout to 2 decimal places
np.set_printoptions(precision=2, suppress=True)
device = "cuda:0"

def get_prompt(env):
    prompt = input("Enter prompt. Use <...> to denote placeholders.")

    # Get all instances of <whatever> in the prompt
    pattern = r"<(.*?)>"
    matches = re.findall(pattern, prompt)

    if len(matches) == 0:
        print("No placeholders found in prompt.")
        return prompt, {}
    else:
        for i, match in enumerate(matches):
            print(f"Placeholder {i}: {match}")
        print(f"Please select {len(matches)} pixels for the placeholders.")
        
        image_cv2 = env.manipulator_interface.primary_img
        image_cv2 = cv2.resize(image_cv2, (256, 256))

        scale = 4
        base_resized_image = cv2.resize(image_cv2.copy(), (image_cv2.shape[0]*scale, image_cv2.shape[1]*scale))

        pixel_dict = {}

        # Define vis tools
        font = cv2.FONT_HERSHEY_SIMPLEX
        fontScale = 0.75
        color = (255, 0, 0)
        thickness = 1

        # Ask users to annotate all the placeholders
        for key in matches:
            annotated_img = cv2.cvtColor(base_resized_image.copy(), cv2.COLOR_BGR2RGB)
            for k, (x, y) in pixel_dict.items():
                annotated_img = cv2.circle(annotated_img, (x,y), radius=3, color=color, thickness=-1)
                annotated_img = cv2.putText(annotated_img, k, (x, y + 20), font, 
                        fontScale, color, thickness, cv2.LINE_AA)
            cv2.imshow('image', annotated_img)

            # cv2.imshow('image', base_image) 

            def click_event(event, x, y, flags, params): 
                # checking for left mouse clicks 
                if event == cv2.EVENT_LBUTTONDOWN or event==cv2.EVENT_RBUTTONDOWN: 
                    print(x, y)
                    pixel_dict[key] = (x, y)
                    
                    # displaying the coordinates
                    cv2.imshow(
                        'image', 
                        cv2.circle(annotated_img.copy(), (x,y), radius=3, color=(0, 0, 255), thickness=-1)
                    ) 

            # setting mouse handler for the image 
            # and calling the click_event() function 
            cv2.setMouseCallback('image', click_event) 

            # wait for a key to be pressed to exit 
            cv2.waitKey(0) 

            # close the window 
            cv2.destroyAllWindows()

            print(key, pixel_dict[key])

        pixel_dict_rescaled = {k: np.round(np.array(v) / scale).astype(int) for k, v in pixel_dict.items()}
        print(pixel_dict_rescaled)

        filled_in_prompt = prompt

        print("Plotting points...")

        # plt.imshow(image_cv2)
        # for k, (x, y) in pixel_dict_rescaled.items():
        #     plt.scatter(x, y, color='red')
        #     plt.text(x + 5, y, k)
        #     filled_in_prompt = filled_in_prompt.replace(f"<{k}>", f"[{x}, {y}]")
        # plt.show()

        annotated_img = cv2.cvtColor(image_cv2.copy(), cv2.COLOR_BGR2RGB)
        for k, (x, y) in pixel_dict_rescaled.items():
            annotated_img = cv2.circle(annotated_img, (x,y), radius=3, color=color, thickness=-1)
            annotated_img = cv2.putText(annotated_img, k, (x, y + 20), font, 
                    fontScale, color, thickness, cv2.LINE_AA)
            filled_in_prompt = filled_in_prompt.replace(f"<{k}>", f"[{x}, {y}]")
        
        cv2.imshow('image', annotated_img)
        cv2.waitKey(0) 

        # close the window 
        cv2.destroyAllWindows()

        return filled_in_prompt, pixel_dict_rescaled
    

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
        # No policy server, load the model here
        vla = load_vla(
                "/home/will/Research/steerable-vla/models/prism-dinosiglip-224px+mx-bridge+n1+b32+x7--saturn_bridge/checkpoints/step-060000-epoch-07-loss=0.0638.pt",
                hf_token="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",
                load_for_training=False,
            ).to(device, dtype=torch.bfloat16)
        
    if FLAGS.use_fast:
        raise NotImplementedError("TODO: Make sure FAST tokenizer stuff is all correct.")
        fast_tokenizer = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
        fast_tokenizer.time_horizon = 8
        fast_tokenizer.action_dim = 7

    # Load Dataset Statistics from Disk (if passing a path to a fine-tuned model)
    unnorm_key = FLAGS.dataset_stats
    if ".json" in FLAGS.dataset_stats:
        assert (
            "dataset_statistics.json" in FLAGS.dataset_stats
        ), "Please provide the correct dataset statistics file."
        path = os.path.expanduser(FLAGS.dataset_stats)
        print(f"Loading custom dataset statistics .json from: {path}")

        with open(path, "r") as f:
            vla.norm_stats = json.load(f)

            # assume only one key in the .json file and gets the key
            dataset_names = vla.norm_stats.keys()
            assert (
                len(dataset_names) == 1
            ), "Only one dataset name should be in the .json file."
            unnorm_key = list(dataset_names)[0]

    print(f"Un-normalization key: {unnorm_key}")

    for ep_idx in range(100):
        obs, info = env.reset()
        obs, info = env.reset()

        episode_return = 0.0
        
        image = obs["image_primary"]
        image_cv2 = image.copy() # cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        prompt = ""

        cv2.destroyAllWindows()
        while len(prompt) == 0:
            prompt, pixel_dict = get_prompt(env)
        print(f"Got prompt: {prompt}")

        # running rollouts
        chunk_step = 0 # Only used when action chunking
        images = []
        commands = {}

        for t in tqdm(range(500)):
            try:   
                start_time = time.time()
                image = obs["image_primary"]
                
                if FLAGS.show_img:
                    image_bgr = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)  # convert to RGB
                    
                    for k, (x, y) in pixel_dict.items():
                        image_bgr = cv2.circle(image_bgr, (x,y), radius=3, color=(255,0,0), thickness=-1)
                    # capture "r" key and reset

                    cv2.imshow("image", image_bgr)
                    if cv2.waitKey(10) & 0xFF == ord("r"):
                        break

                image_cond = Image.fromarray(image)
                images.append(image_cond)
                commands[t] = {
                    "prompt": prompt,
                    "pixel_dict": pixel_dict
                }
                # inputs = processor(prompt, image_cond).to(device, dtype=torch.bfloat16)

                if FLAGS.use_policy_server and not FLAGS.use_fast:
                    # prompt = f"A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: What action should the robot take to {instruction}? ASSISTANT:"

                    # Below prompt is used for base OpenVLA, as downloaded from Huggingface
                    # prompt = f"In: What action should the robot take to {instruction}?\nOut:"

                    print("sending image to VLA")
                    url = f"http://{FLAGS.host}:{FLAGS.local_port}/act"

                    with DelayedKeyboardInterrupt():
                        output = requests.post(
                            url,
                            json={
                                    "image": json_numpy.dumps(np.array(image, dtype=np.uint8)), 
                                    "instruction": prompt,
                                    "unnorm_key": "bridge_orig",
                                }
                        ).json()

                    json_output = json.loads(output)
                    action = json_output["action"]

                    print(f"Action: {action}, {type(action)}")

                    action = np.array(action)
                elif FLAGS.use_policy_server and FLAGS.use_fast:
                    raise NotImplementedError
                elif not FLAGS.use_policy_server and FLAGS.use_fast:
                    raise NotImplementedError
                else:
                    # Predict Action (7-DoF; un-normalize for BridgeData V2)
                    action = vla.predict_action(
                        image_cond, prompt, unnorm_key=unnorm_key, do_sample=False
                    )
                    
                if FLAGS.use_fast:
                    raise NotImplementedError
                    if chunk_step == 0:
                        print('generated:', action.shape)
                        action -= 32001
                        actions = fast_tokenizer.decode(action.reshape(1, -1))[0]
                        
                    normalized_actions = actions[chunk_step]
                    action = np.where(
                        action_norm_mask,
                        0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
                        normalized_actions,
                    )

                    chunk_step += 1
                    if chunk_step >= FLAGS.chunk_len:
                        chunk_step = 0
                else:
                    assert (
                        len(action) == 7
                    ), f"Action size should be in x, y, z, rx, ry, rz, gripper"

                print("--- VLA inference took %s seconds ---" % (time.time() - start_time))
                print(f" Step {t}: performing action: {action}")

                if FLAGS.clip_actions:
                    action[:6] = np.clip(action[:6], -0.02, 0.02)
                    action[3:6] = np.clip(action[3:6], -0.01, 0.01)
                    print(f"Clipped action: {action}")

                # step env -- info contains full "chunk" of observations for logging
                # obs only contains observation for final step of chunk
                obs, reward, done, trunc, info = env.step(action)

                episode_return += reward

                if done:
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
                print("Pausing for new user input.")
                prompt, pixel_dict = get_prompt(env)
                
                if len(prompt) == 0:
                    break
                print(f"Got prompt: {prompt}")

        print(f"Episode return: {episode_return}")
        save = input("Save rollout? Type n to not save, anything else to save.")

        if save != "n":
            # Save the rollout
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            rollout_dir = os.path.join(FLAGS.path_to_rollouts_dir, f"{ep_idx}-{timestamp}")
            
            print(f"Saving rollout to {rollout_dir}")
            os.makedirs(os.path.join(rollout_dir, "images"), exist_ok=True)
            for i, image in enumerate(images):
                image.save(os.path.join(rollout_dir, "images", f"{i}.png"))

            with open(os.path.join(rollout_dir, "commands.json"), "w") as f:
                json.dump(commands, f)


if __name__ == "__main__":
    app.run(main)
