"""
This script to eval OpenVLA model on bridge data robot setup.
"""

from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image, ImageDraw, ImageFont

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
import textwrap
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
flags.DEFINE_integer("sticky_gripper_steps", 3, "Cannot change gripper for this many steps after opening/closing.")
flags.DEFINE_bool("use_policy_server", True, "Use the policy server.")
flags.DEFINE_string("host", "0.0.0.0", "Host for the policy server.")
flags.DEFINE_integer("local_port", 8000, "Port for the policy server.")
flags.DEFINE_string(
    "dataset_stats",
    "bridge_orig",
    "Path to the dataset stats json file, default to brige_orig.",
)
flags.DEFINE_string("reasoner_host", "0.0.0.0", "Host for the reasoner server.")
flags.DEFINE_integer("reasoner_port", 8000, "Port for the policy server.")

flags.DEFINE_string(
    "path_to_rollouts_dir",
    "./rollouts_dual",
    "Path to where rollouts are saved.",
)
# Example lora_adapter_dir: "adapter-tmp/openvla-7b+serl_demos+b4+lr-2e-05+lora-r32+dropout-0.0+q-4bit/"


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

    # format the prompt
    # prompt = f"In: What action should the robot take to {FLAGS.text_cond}?\nOut:"
    # print(prompt)

    prompt = ""
    for i in range(100):
        obs, info = env.reset()
        obs, info = env.reset()

        episode_return = 0.0
        
        image = obs["image_primary"]
        image_cv2 = image.copy() # cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        cv2.destroyAllWindows()
        # while len(prompt) == 0:
        #     prompt, pixel_dict = get_prompt(env)

        if len(prompt) == 0:
            new_prompt = ""
            while len(new_prompt) == 0:
                new_prompt, pixel_dict = get_prompt(env)
            prompt = new_prompt
        else:
            new_prompt, pixel_dict = get_prompt(env)
            if len(new_prompt) > 0:
                prompt = new_prompt
            else:
                print(f"New prompt is empty, using old prompt: {prompt}")

        print(f"Got prompt: {prompt}")
        command = prompt
        points_to_draw = []
        # running rollouts

        images = []
        reasonings = {}

        obs, info = env.reset()
                
        for t in tqdm(range(120)):
            try:   
                start_time = time.time()

                image = obs["image_primary"]
                pil_image = Image.fromarray(image)
                
                
                # if FLAGS.show_img:
                #     image_bgr = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)  # convert to RGB
                    
                #     # for k, (x, y) in pixel_dict.items():
                #     #     image_bgr = cv2.circle(image_bgr, (x,y), radius=3, color=(255,0,0), thickness=-1)
                #     # # capture "r" key and reset

                #     cv2.imshow("image", image_bgr)
                #     if cv2.waitKey(10) & 0xFF == ord("r"):
                #         break

                # Check if the prompt is a task or command. If it contains -c at the end, it is a command,
                # meaning the reasoner does NOT need to be queried.

                if t % 5 == 0 and "-c" not in prompt:
                    # Query the reasoner
                    print("sending image to reasoner")
                    url = f"http://{FLAGS.reasoner_host}:{FLAGS.reasoner_port}/act"
                    with DelayedKeyboardInterrupt():
                        output = requests.post(
                            url,
                            json={
                                    "image": json_numpy.dumps(np.array(image, dtype=np.uint8)), 
                                    "instruction": prompt,
                                    "unnorm_key": unnorm_key,
                                }
                        ).json()
                    json_output = json.loads(output)

                    rationale = json_output["generations"]["RATIONALE"]
                    command = json_output["generations"]["COMMAND"]
                    action = json_output["action"]

                    print(f"Rationale: {rationale}")
                    print(f"Command: {command}")

                    # Generate an image visualizing the rationale

                    text_image = np.ones([480, 480, 3], dtype=np.uint8) * 255
                    text_image = Image.fromarray(text_image)

                    draw = ImageDraw.Draw(text_image)

                    # Define the text and font
                    font = ImageFont.load_default(15)  # You can replace this with your own font

                    # Define text position and color
                    position = (10, 10)  # x, y position of the text
                    text_color = (0, 0, 0)  # White color

                    task_text = textwrap.fill(f"TASK: {prompt}", width=65)
                    step_text = textwrap.fill(f"STEP: {t}", width=65)
                    rationale_text = textwrap.fill(f"RATIONALE: {rationale}", width=65)
                    command_text = textwrap.fill(f"COMMAND: {command}", width=65)

                    all_text = "\n\n".join([task_text, step_text, rationale_text, command_text])

                    draw.text(position, all_text, fill=text_color, font=font)

                    # Extract all coords from the command
                    pattern = r'\[(\d+),\s*(\d+)\]'
                    matches = re.findall(pattern, command)
                    points_to_draw = [[int(x), int(y)] for x, y in matches]
                    
                if "-c" in prompt:
                    old_command = command
                    command = prompt.split("-c")[0].strip()
                    # Generate an image visualizing the rationale

                    if command != old_command:
                        text_image = np.ones([480, 480, 3], dtype=np.uint8) * 255
                        text_image = Image.fromarray(text_image)

                        draw = ImageDraw.Draw(text_image)

                        # Define the text and font
                        font = ImageFont.load_default(15)  # You can replace this with your own font

                        # Define text position and color
                        position = (10, 10)  # x, y position of the text
                        text_color = (0, 0, 0)  # White color

                        task_text = textwrap.fill(f"TASK: {prompt}", width=65)
                        step_text = textwrap.fill(f"STEP: {t}", width=65)
                        command_text = textwrap.fill(f"COMMAND: {command}", width=65)

                        all_text = "\n\n".join([task_text, step_text, command_text])

                        draw.text(position, all_text, fill=text_color, font=font)

                        # Extract all coords from the command
                        pattern = r'\[(\d+),\s*(\d+)\]'
                        matches = re.findall(pattern, command)
                        points_to_draw = [[int(x), int(y)] for x, y in matches]

                if FLAGS.use_policy_server:
                    # prompt = f"A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: What action should the robot take to {instruction}? ASSISTANT:"

                    # Below prompt is used for base OpenVLA, as downloaded from Huggingface
                    # prompt = f"In: What action should the robot take to {instruction}?\nOut:"

                    # print("sending image to VLA")
                    url = f"http://{FLAGS.host}:{FLAGS.local_port}/act"

                    print(command)
                    with DelayedKeyboardInterrupt():
                        output = requests.post(
                            url,
                            json={
                                    "image": json_numpy.dumps(np.array(image, dtype=np.uint8)), 
                                    "instruction": command,
                                    "unnorm_key": "bridge_orig",
                                }
                        ).json()

                    json_output = json.loads(output)
                    json_action = json_output["action"]

                    print(f"Action: {json_action}")

                    action = np.array(json_action)
                else:
                    # Predict Action (7-DoF; un-normalize for BridgeData V2)
                    
                    action = vla.predict_action(
                        pil_image, prompt, unnorm_key=unnorm_key, do_sample=False
                    )
                    
                reasonings[str(t)] = {
                    "RATIONALE": rationale,
                    "COMMAND": command,
                }
                images.append(pil_image)

                # TODO: Remove when using action chunking
                # assert (
                #     len(action) == 7
                # ), f"Action size should be in x, y, z, rx, ry, rz, gripper"

                # print("--- VLA inference took %s seconds ---" % (time.time() - start_time))
                # print(f" Step {i}: performing action: {action}")

                if FLAGS.clip_actions:
                    action[:6] = np.clip(action[:6], -0.03, 0.03)
                    # TODO: Remove when debugging
                    action[3:6] = np.clip(action[3:6], -0.01, 0.01)
                    # print(f"Clipped action: {action}")

                # Save visualization image
                # Concatenate image and text image
                pil_image_with_points = pil_image.copy()

                # Plot all the points in points_to_draw
                draw = ImageDraw.Draw(pil_image_with_points)
                for point in points_to_draw:
                    x, y = point
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 0, 0), outline=(255, 0, 0))
                    draw.text((x + 5, y), f"[{x}, {y}]", fill=(255, 0, 0))

                # Resize the image to 480x480
                resized_pil_image = pil_image_with_points.resize((480, 480))
                combined_image = np.concatenate(
                    (np.array(resized_pil_image), np.array(text_image)), axis=1
                )
                combined_image = Image.fromarray(combined_image)

                # Save the image
                combined_image.save(f"/home/will/Research/steerable-vla/vis_imgs/{t}.png")
                combined_image.save("current_image.png")

                if FLAGS.show_img:
                    image_bgr = cv2.cvtColor(np.array(combined_image).copy(), cv2.COLOR_RGB2BGR)  # convert to RGB
                    
                    # for k, (x, y) in pixel_dict.items():
                    #     image_bgr = cv2.circle(image_bgr, (x,y), radius=3, color=(255,0,0), thickness=-1)
                    # # capture "r" key and reset

                    cv2.imshow("image", image_bgr)
                    if cv2.waitKey(10) & 0xFF == ord("r"):
                        break

                # step env -- info contains full "chunk" of observations for logging
                # obs only contains observation for final step of chunk
                obs, reward, done, trunc, info = env.step(action)

                episode_return += reward

                if done:
                    break

            except KeyboardInterrupt:
                break
                # TODO: Add back in when using interactive mode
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
            rollout_dir = os.path.join(FLAGS.path_to_rollouts_dir, f"{prompt.replace(' ', '_')}-{timestamp}")
            
            print(f"Saving rollout to {rollout_dir}")
            os.makedirs(os.path.join(rollout_dir, "images"), exist_ok=True)
            for i, image in enumerate(images):
                image.save(os.path.join(rollout_dir, "images", f"{i}.png"))

            with open(os.path.join(rollout_dir, "reasoning.json"), "w") as f:
                json.dump(reasonings, f)

        


if __name__ == "__main__":
    app.run(main)
