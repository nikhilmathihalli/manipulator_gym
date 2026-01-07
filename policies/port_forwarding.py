# prompt = f"A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: What action should the robot take to {instruction}? ASSISTANT:"

# Below prompt is used for base OpenVLA, as downloaded from Huggingface
# prompt = f"In: What action should the robot take to {instruction}?\nOut:"


import getpass
import subprocess
import atexit
from absl import app, flags, logging


from absl import app, flags
import sys

FLAGS = flags.FLAGS
flags.DEFINE_string("host", "0.0.0.0", "Host for the policy server.")
flags.DEFINE_integer("local_port", 8000, "Port for the policy server.")

def main(argv):
    # Now it's safe to use FLAGS
    url = f"http://localhost:{FLAGS.local_port}/act"
    print(f"Server URL: {url}")

    def start_port_forward(remote_host, remote_port, local_port, ssh_port=22):
        user = getpass.getuser()
        ssh_cmd = (
            f"ssh -L {local_port}:localhost:{remote_port} "
            f"-N -f -C -o ExitOnForwardFailure=yes "
            f"{user}@{remote_host}"
        )
        print(ssh_cmd)
        subprocess.run(ssh_cmd, shell=True, check=True)
        print(f"Port forwarding established: localhost:{local_port} -> {remote_host}:{remote_port}")

        # Automatically close port forwarding when script exits
        def stop_port_forward():
            subprocess.run(f"lsof -ti:{local_port} | xargs kill -9", shell=True)
            print(f"Closed port forwarding on port {local_port}")

        atexit.register(stop_port_forward)

    start_port_forward(
        remote_host=FLAGS.host,
        remote_port=FLAGS.local_port,
        local_port=FLAGS.local_port,
        ssh_port=2222  # replace with your SSH port
    )

if __name__ == "__main__":
    app.run(main)