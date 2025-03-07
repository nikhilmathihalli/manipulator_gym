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

from manipulator_gym.manipulator_env import ManipulatorEnv
from manipulator_gym.interfaces.interface_service import ActionClientInterface
from manipulator_gym.utils.gym_wrappers import ClipActionBoxBoundary, ConvertState2Proprio, ResizeObsImageWrapper

from prismatic.models import load, load_vla

FLAGS = flags.FLAGS
flags.DEFINE_string("ip", "localhost", "IP address of the robot server.")
flags.DEFINE_integer("port", 5556, "Port of the manipulator server.")
flags.DEFINE_bool("show_img", False, "Whether to visualize the images or not.")
# flags.DEFINE_string(
#     "text_cond", "put the banana on the plate", "Language prompt for the task."
# )
flags.DEFINE_string("lora_adapter_dir", None, "Path to the LORA adapter directory.")
flags.DEFINE_bool("clip_actions", False, "Clip actions to 0.02")
flags.DEFINE_string(
    "dataset_stats",
    "bridge_orig",
    "Path to the dataset stats json file, default to brige_orig.",
)
# Example lora_adapter_dir: "adapter-tmp/openvla-7b+serl_demos+b4+lr-2e-05+lora-r32+dropout-0.0+q-4bit/"


# np decimal printout to 2 decimal places
np.set_printoptions(precision=2, suppress=True)
device = "cuda:0"

def get_prompt(image_cv2):
    prompt = input("Enter prompt. Use <...> to denote placeholders.")

    # Get all instances of <whatever> in the prompt
    pattern = r"<(.*?)>"
    matches = re.findall(pattern, prompt)

    if len(matches == 0):
        print("No placeholders found in prompt.")
        return prompt
    else:
        for i, match in enumerate(matches):
            print(f"Placeholder {i}: {match}")
        print(f"Please select {len(matches)} pixels for the placeholders.")
        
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
        print(f"The filled in prompt is: {filled_in_prompt}")

        plt.imshow(image_cv2)
        for k, (x, y) in pixel_dict_rescaled.items():
            plt.scatter(x, y, color='red')
            plt.text(x + 5, y, k)
            filled_in_prompt = filled_in_prompt.replace(f"<{k}>", f"[{x}, {y}]")
        plt.show()

        return filled_in_prompt
    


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

    vla = load_vla(
            "",
            hf_token="",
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
        import json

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

    for i in range(100):
        obs, info = env.reset()
        
        image = obs["image_primary"]
        image_cv2 = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        episode_return = 0.0

        prompt = get_prompt(image_cv2)

        print(f"Got prompt: {prompt}")

        # running rollouts
        try:           
            for i in range(100):
                start_time = time.time()

                image = obs["image_primary"]
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # convert to RGB

                if FLAGS.show_img:
                    cv2.imshow("image", image)
                    # capture "r" key and reset
                    if cv2.waitKey(10) & 0xFF == ord("r"):
                        break

                image_cond = Image.fromarray(image)
                # inputs = processor(prompt, image_cond).to(device, dtype=torch.bfloat16)

                # Predict Action (7-DoF; un-normalize for BridgeData V2)
                action = vla.predict_action(
                    image_cond, prompt, unnorm_key=unnorm_key, do_sample=False
                )
                assert (
                    len(action) == 7
                ), f"Action size should be in x, y, z, rx, ry, rz, gripper"

                print("--- VLA inference took %s seconds ---" % (time.time() - start_time))
                print(f" Step {i}: performing action: {action}")

                if FLAGS.clip_actions:
                    action[:6] = np.clip(action[:6], -0.02, 0.02)
                    print(f"Clipped action: {action}")

                # step env -- info contains full "chunk" of observations for logging
                # obs only contains observation for final step of chunk
                obs, reward, done, trunc, info = env.step(action)
                episode_return += reward

                if done:
                    break

            print(f"Episode return: {episode_return}")
        except KeyboardInterrupt:
            env.reset()


if __name__ == "__main__":
    app.run(main)
