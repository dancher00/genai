# Copyright (c) 2022-2026. DistrictPatrol: run Quadcopter from this repo.
# SPDX-License-Identifier: BSD-3-Clause

"""Run Isaac-Quadcopter-Direct-v0 with zero action agent (using DistrictPatrol copy)."""

import sys
from pathlib import Path

# Add DistrictPatrol extension source so DistrictPatrol package is importable when run via isaaclab.sh -p <this_script>
_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXTENSION_SOURCE = _REPO_ROOT / "source" / "DistrictPatrol"
if str(_EXTENSION_SOURCE) not in sys.path:
    sys.path.insert(0, str(_EXTENSION_SOURCE))

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# Nadir camera requires the rendering pipeline; ensure it is enabled
if "--enable_cameras" not in sys.argv:
    sys.argv.append("--enable_cameras")

# add argparse arguments
parser = argparse.ArgumentParser(description="Zero agent for Quadcopter (DistrictPatrol).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Isaac-Quadcopter-Direct-v0", help="Task name (default: Isaac-Quadcopter-Direct-v0).")
parser.add_argument("--save_nadir", type=str, default=None, help="Save one nadir camera frame to this path (e.g. nadir.png) after first step.")
parser.add_argument("--show_nadir", action="store_true", help="Show nadir camera image in a window (uses 1 env if --num_envs not set).")
parser.add_argument("--seed", type=int, default=42, help="Random seed for the environment (default: 42).")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401  # for parse_env_cfg
from isaaclab.sensors import save_images_to_file
import DistrictPatrol  # noqa: F401  # register Quadcopter task (overrides IsaacLab's same id)
from isaaclab_tasks.utils import parse_env_cfg


def main():
    """Zero actions agent with Quadcopter environment."""
    num_envs = args_cli.num_envs
    if args_cli.show_nadir and num_envs is None:
        num_envs = 1
        print("[INFO]: --show_nadir set, using num_envs=1")
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=num_envs, use_fabric=not args_cli.disable_fabric
    )
    env_cfg.seed = args_cli.seed
    # create environment (uses DistrictPatrol's QuadcopterEnv)
    env = gym.make(args_cli.task, cfg=env_cfg)

    # print info (this is a vectorized environment)
    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")
    print(f"[INFO]: num_envs = {env.unwrapped.num_envs}")
    # reset environment
    obs, _ = env.reset()
    saved_nadir = False

    # Nadir display: try OpenCV window; if no GUI (e.g. opencv-headless), save to file for external viewer
    use_cv2_window = False
    use_nadir_file = False
    _nadir_latest_path = str(Path.cwd() / "nadir_latest.png")
    if args_cli.show_nadir and "nadir_rgb" in obs:
        try:
            import cv2
            # Probe whether imshow is available (often missing in opencv-python-headless / conda)
            img0 = obs["nadir_rgb"][0].cpu().numpy()
            cv2.imshow("Nadir camera", img0)
            cv2.waitKey(1)
            use_cv2_window = True
            _nadir_scale = 3
        except Exception as e:
            print(f"[INFO]: OpenCV window not available ({e}). Writing nadir to: {_nadir_latest_path}")
            print("[INFO]: Open in another terminal with:  feh -R nadir_latest.png   (or eog, gpicview)")
            use_nadir_file = True

    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # compute zero actions
            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            # apply actions
            obs, _, _, _, _ = env.step(actions)
            # optional: save one nadir camera image (env 0)
            if args_cli.save_nadir and not saved_nadir and "nadir_rgb" in obs:
                _img = obs["nadir_rgb"][:1].float() / 255.0
                save_images_to_file(_img, args_cli.save_nadir)
                print(f"[INFO]: Saved nadir frame to {args_cli.save_nadir}")
                saved_nadir = True
            # optional: show nadir camera (window or file for external viewer)
            if (use_cv2_window or use_nadir_file) and "nadir_rgb" in obs:
                if use_cv2_window:
                    import cv2
                    img = obs["nadir_rgb"][0].cpu().numpy()
                    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    img_big = cv2.resize(img_bgr, (img.shape[1] * _nadir_scale, img.shape[0] * _nadir_scale), interpolation=cv2.INTER_NEAREST)
                    cv2.imshow("Nadir camera", img_big)
                    cv2.waitKey(1)
                else:
                    _img = obs["nadir_rgb"][:1].float() / 255.0
                    save_images_to_file(_img, _nadir_latest_path)

    if use_cv2_window:
        try:
            import cv2
            cv2.destroyAllWindows()
        except Exception:
            pass
    # close the simulator
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
