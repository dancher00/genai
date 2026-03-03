# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
from pathlib import Path

# Add DistrictPatrol extension source so DistrictPatrol package is importable when run via isaaclab.sh -p <this_script>
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_EXTENSION_SOURCE = _REPO_ROOT / "source" / "DistrictPatrol"
if str(_EXTENSION_SOURCE) not in sys.path:
    sys.path.insert(0, str(_EXTENSION_SOURCE))

from isaaclab.app import AppLauncher

# Nadir/forward cameras require the rendering pipeline; ensure it is enabled
if "--enable_cameras" not in sys.argv:
    sys.argv.append("--enable_cameras")

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play with an RL agent from RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record third-person camera video.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video in steps (ignored if --video_length_sec is set).")
parser.add_argument("--video_length_sec", type=float, default=None, help="Length of the recorded video in seconds (overrides --video_length).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--goal_x", type=float, default=None, help="Fixed goal X position in world coordinates.")
parser.add_argument("--goal_y", type=float, default=None, help="Fixed goal Y position in world coordinates.")
parser.add_argument("--goal_z", type=float, default=None, help="Fixed goal Z position (height) in world coordinates.")
parser.add_argument(
    "--interactive",
    action="store_true",
    default=False,
    help="Interactive mode: type 'x y z' in terminal to change goal during flight.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# enable video (and cameras) when --video or when --video_length_sec is set
if args_cli.video or args_cli.video_length_sec is not None:
    args_cli.video = True
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import threading
import time

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import DistrictPatrol.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # Set fixed goal position if provided via command line
    if args_cli.goal_x is not None or args_cli.goal_y is not None or args_cli.goal_z is not None:
        # Use provided values or defaults
        goal_x = args_cli.goal_x if args_cli.goal_x is not None else 0.0
        goal_y = args_cli.goal_y if args_cli.goal_y is not None else 0.0
        goal_z = args_cli.goal_z if args_cli.goal_z is not None else 1.0
        if hasattr(env_cfg, "fixed_goal_pos"):
            env_cfg.fixed_goal_pos = (goal_x, goal_y, goal_z)
            print(f"[INFO] Using fixed goal position: ({goal_x}, {goal_y}, {goal_z})")

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # Set goal after env creation (alternative to fixed_goal_pos in config)
    # This allows dynamic goal setting even if not in config
    if args_cli.goal_x is not None or args_cli.goal_y is not None or args_cli.goal_z is not None:
        goal_x = args_cli.goal_x if args_cli.goal_x is not None else 0.0
        goal_y = args_cli.goal_y if args_cli.goal_y is not None else 0.0
        goal_z = args_cli.goal_z if args_cli.goal_z is not None else 1.0
        if hasattr(env.unwrapped, "set_goal"):
            env.unwrapped.set_goal((goal_x, goal_y, goal_z), env_id=0)
            print(f"[INFO] Goal set via set_goal(): ({goal_x}, {goal_y}, {goal_z})")

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # Video: we record only the third-person camera (no RecordVideo / screen capture)
    if args_cli.video:
        if args_cli.video_length_sec is not None:
            print(f"[INFO] Will record third-person camera only ({args_cli.video_length_sec} s).")
        else:
            print(f"[INFO] Will record third-person camera only ({args_cli.video_length} steps).")

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # Video length in frames (from seconds or steps)
    if args_cli.video_length_sec is not None:
        video_length_frames = max(1, int(args_cli.video_length_sec / dt))
    else:
        video_length_frames = args_cli.video_length

    # Third-person camera video recording (when --video and env provides third_person_rgb)
    video_frames_third_person = []
    video_folder_third_person = os.path.join(log_dir, "videos", "play")
    if args_cli.video:
        os.makedirs(video_folder_third_person, exist_ok=True)

    def _get_third_person_frame(env, obs):
        """Get third-person RGB frame from env (env 0). Returns numpy (H,W,3) uint8 or None. Never raises."""
        try:
            if isinstance(obs, dict) and "third_person_rgb" in obs:
                frame = obs["third_person_rgb"][0]
            elif getattr(env.unwrapped, "_last_observations", None) is not None:
                lo = env.unwrapped._last_observations
                if isinstance(lo, dict) and "third_person_rgb" in lo:
                    frame = lo["third_person_rgb"][0]
                else:
                    return None
            elif hasattr(env.unwrapped, "get_observations"):
                full = env.unwrapped.get_observations()
                if isinstance(full, dict) and "third_person_rgb" in full:
                    frame = full["third_person_rgb"][0]
                else:
                    return None
            else:
                return None
            if hasattr(frame, "cpu"):
                frame = frame.cpu().numpy()
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            frame = np.rot90(frame, k=-1, axes=(0, 1))
            return frame
        except Exception:
            return None

    def _write_third_person_video(frames, folder, fps, dt):
        if not frames:
            print("[INFO] No third-person frames recorded (simulation may have exited before any step).")
            return
        try:
            import imageio
            fps_val = fps if fps and fps > 0 else (1.0 / dt if dt else 30.0)
            out_path = os.path.join(folder, "third_person.mp4")
            writer = imageio.get_writer(out_path, fps=fps_val, codec="libx264", quality=8)
            for f in frames:
                writer.append_data(f)
            writer.close()
            print(f"[INFO] Third-person camera video saved: {out_path}")
        except Exception as e:
            print(f"[WARN] Could not save third-person video: {e}")

    # Observation for policy: wrapper may return dict with "policy" key or raw tensor
    def _policy_obs(obs):
        if isinstance(obs, dict) and "policy" in obs:
            return obs["policy"]
        return obs

    # reset environment
    obs = env.get_observations()
    timestep = 0
    episode_count = 0
    sim_error = None
    video_written = False

    # Wait for simulation window to be running (it can be False briefly after setup)
    wait_timeout = 10.0
    wait_start = time.time()
    while not simulation_app.is_running() and (time.time() - wait_start) < wait_timeout:
        print("[INFO] Waiting for simulation window...")
        time.sleep(0.5)
    if not simulation_app.is_running():
        print("[WARN] Simulation app not running after {:.0f}s. Exiting.".format(wait_timeout))
    else:
        if args_cli.interactive:
            print("[INFO] Interactive mode: type 'x y z' and press Enter to change goal (e.g. 5 -3 8)")
        print("[INFO] Starting play loop (close the app window to stop)...")

    pending_goal_ref = [None]  # [None] or [(x,y,z)]
    goal_lock = threading.Lock()

    def _input_thread():
        while True:
            try:
                line = input().strip()
            except EOFError:
                break
            parts = line.split()
            if len(parts) == 3:
                try:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    with goal_lock:
                        pending_goal_ref[0] = (x, y, z)
                    print(f"[Interactive] New goal: ({x}, {y}, {z})")
                except ValueError:
                    print("[Interactive] Enter three numbers: x y z (e.g. 5 -3 8)")
            elif line and not line.startswith("#"):
                print("[Interactive] Enter three numbers: x y z (e.g. 5 -3 8)")

    if args_cli.interactive:
        input_thread = threading.Thread(target=_input_thread, daemon=True)
        input_thread.start()

    try:
        while simulation_app.is_running():
            with goal_lock:
                new_goal = pending_goal_ref[0]
                pending_goal_ref[0] = None
            if new_goal is not None and hasattr(env.unwrapped, "set_goal"):
                env.unwrapped.set_goal(new_goal, env_id=0)
            start_time = time.time()
            try:
                with torch.inference_mode():
                    actions = policy(_policy_obs(obs))
                    obs, _, dones, _ = env.step(actions)
                    policy_nn.reset(dones)
                    if dones.any():
                        episode_count += 1
                        print(f"[INFO] Episode {episode_count} finished. Resetting...")
                        obs = env.get_observations()
                        timestep = 0
            except Exception as e:
                sim_error = e
                print(f"[WARN] Simulation step error: {e}")
                import traceback
                traceback.print_exc()
                break
            if args_cli.video and len(video_frames_third_person) < video_length_frames:
                frame = _get_third_person_frame(env, obs)
                if frame is not None:
                    video_frames_third_person.append(frame)
                if len(video_frames_third_person) >= video_length_frames:
                    _write_third_person_video(video_frames_third_person, video_folder_third_person, fps=1.0 / dt, dt=dt)
                    video_written = True
                    print("[INFO] Video saved. Continuing simulation (close window to stop)...")
            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        if args_cli.video and not video_written and video_frames_third_person:
            _write_third_person_video(video_frames_third_person, video_folder_third_person, fps=1.0 / dt, dt=dt)
    env.close()
    if sim_error:
        raise sim_error


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
