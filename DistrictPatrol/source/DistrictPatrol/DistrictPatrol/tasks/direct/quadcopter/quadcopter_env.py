# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# DistrictPatrol: copy of Isaac-Quadcopter-Direct-v0.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from pathlib import Path

import numpy as np
import gymnasium as gym
import torch

import omni.ui
import isaacsim
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.markers import VisualizationMarkers
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.ui.widgets import ImagePlot
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_mul, subtract_frame_transforms

##
# Pre-defined configs
##
from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip
from isaaclab.markers import CUBOID_MARKER_CFG  # isort: skip

# Path to street USD scene relative to repo root (New Folder = light version, fewer textures)
_REPO_ROOT = Path(__file__).resolve().parents[6]
WORLD_STREET_USD_PATH = str(_REPO_ROOT / "New Folder" / "lowpoly_street_free2.usdc")


class QuadcopterEnvWindow(BaseEnvWindow):
    """Window manager for the Quadcopter environment."""

    def __init__(self, env: QuadcopterEnv, window_name: str = "IsaacLab"):
        """Initialize the window.

        Args:
            env: The environment object.
            window_name: The name of the window. Defaults to "IsaacLab".
        """
        # initialize base window
        super().__init__(env, window_name)
        # add custom UI elements
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    # add command manager visualization
                    self._create_debug_vis_ui_element("targets", self.env)
            # Nadir camera view (128x128 placeholder; updated each step from env)
            _placeholder = np.zeros((128, 128, 3), dtype=np.uint8)
            _placeholder[:] = 40  # dark gray
            nadir_style = isaacsim.gui.components.ui_utils.get_style()
            self._nadir_frame = omni.ui.CollapsableFrame(
                title="Nadir camera",
                width=omni.ui.Fraction(1),
                height=0,
                collapsed=False,
                style=nadir_style,
                horizontal_scrollbar_policy=omni.ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=omni.ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            )
            with self._nadir_frame:
                self._nadir_image_plot = ImagePlot(
                    image=_placeholder.copy(),
                    label="RGB",
                    widget_height=200,
                )
                # ImagePlot may expect these from a subclass; set defaults for standalone use
                for plot in (self._nadir_image_plot,):
                    if not hasattr(plot, "_show_min_max"):
                        plot._show_min_max = False
                    if not hasattr(plot, "_unit_scale"):
                        plot._unit_scale = 1.0
                    if not hasattr(plot, "_unit_name"):
                        plot._unit_name = ""
                    if not hasattr(plot, "_enabled_min_max"):
                        plot._enabled_min_max = False
                    if not hasattr(plot, "_min_value"):
                        plot._min_value = 0.0
                    if not hasattr(plot, "_max_value"):
                        plot._max_value = 1.0
            # Forward (course) camera view
            self._forward_frame = omni.ui.CollapsableFrame(
                title="Forward camera",
                width=omni.ui.Fraction(1),
                height=0,
                collapsed=False,
                style=nadir_style,
                horizontal_scrollbar_policy=omni.ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=omni.ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            )
            with self._forward_frame:
                self._forward_image_plot = ImagePlot(
                    image=_placeholder.copy(),
                    label="RGB",
                    widget_height=200,
                )
                for plot in (self._forward_image_plot,):
                    if not hasattr(plot, "_show_min_max"):
                        plot._show_min_max = False
                    if not hasattr(plot, "_unit_scale"):
                        plot._unit_scale = 1.0
                    if not hasattr(plot, "_unit_name"):
                        plot._unit_name = ""
                    if not hasattr(plot, "_enabled_min_max"):
                        plot._enabled_min_max = False
                    if not hasattr(plot, "_min_value"):
                        plot._min_value = 0.0
                    if not hasattr(plot, "_max_value"):
                        plot._max_value = 1.0


@configclass
class QuadcopterEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 10.0
    decimation = 2
    action_space = 4
    observation_space = 12
    state_space = 0
    debug_vis = True

    ui_window_class_type = QuadcopterEnvWindow

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    # Street scene from New Folder (or NewWorld) lowpoly_street_free2.usdc (use terrain_type="plane" if file missing)
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="usd",
        usd_path=WORLD_STREET_USD_PATH,
        env_spacing=2.5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # scene (clone_in_fabric=False avoids "Failed to clone in Fabric" when scene has cameras)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )

    # robot
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    thrust_to_weight = 1.9
    moment_scale = 0.01

    # nadir (downward-looking) camera on the drone
    nadir_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/NadirCamera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, -0.02),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 20.0),
        ),
        width=128,
        height=128,
        update_latest_camera_pose=True,
    )

    # forward (course) camera on the drone — looks along body +X, image upright (no 90° roll)
    forward_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/ForwardCamera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.02, 0.0, 0.0),
            rot=(0.5, -0.5, -0.5, 0.5),
            convention="ros",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 20.0),
        ),
        width=128,
        height=128,
        update_latest_camera_pose=True,
    )

    # reward scales
    lin_vel_reward_scale = -0.05
    ang_vel_reward_scale = -0.01
    distance_to_goal_reward_scale = 15.0


class QuadcopterEnv(DirectRLEnv):
    cfg: QuadcopterEnvCfg

    def __init__(self, cfg: QuadcopterEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Add camera images to observation space for training (vision policies)
        h_n, w_n = cfg.nadir_camera.height, cfg.nadir_camera.width
        h_f, w_f = cfg.forward_camera.height, cfg.forward_camera.width
        self.single_observation_space["nadir_rgb"] = gym.spaces.Box(
            low=0, high=255, shape=(h_n, w_n, 3), dtype=np.uint8
        )
        self.single_observation_space["forward_rgb"] = gym.spaces.Box(
            low=0, high=255, shape=(h_f, w_f, 3), dtype=np.uint8
        )
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, self.num_envs
        )

        # Total thrust and moment applied to the base of the quadcopter
        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        # Goal position
        self._desired_pos_w = torch.zeros(self.num_envs, 3, device=self.device)

        # Logging
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "lin_vel",
                "ang_vel",
                "distance_to_goal",
            ]
        }
        # Get specific body indices
        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()

        # add handle for debug visualization (this is set to a valid handle inside set_debug_vis)
        self.set_debug_vis(self.cfg.debug_vis)
        # Nadir camera: offset below center; quat 180° around X = look down (ROS)
        self._nadir_offset_b = torch.tensor([0.0, 0.0, -0.02], device=self.device, dtype=torch.float32)
        self._nadir_quat_b = torch.tensor([0.0, 1.0, 0.0, 0.0], device=self.device, dtype=torch.float32)
        # Forward camera: offset in front; quat so camera +Z = body +X and image up = body +Z (ROS)
        self._forward_offset_b = torch.tensor([0.02, 0.0, 0.0], device=self.device, dtype=torch.float32)
        self._forward_quat_b = torch.tensor([0.5, -0.5, -0.5, 0.5], device=self.device, dtype=torch.float32)

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        # Spawn nadir and forward cameras under Robot *before* clone so they are cloned with the env
        self._nadir_camera = TiledCamera(self.cfg.nadir_camera)
        self.scene.sensors["nadir_camera"] = self._nadir_camera
        self._forward_camera = TiledCamera(self.cfg.forward_camera)
        self.scene.sensors["forward_camera"] = self._forward_camera

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        # Fix USD scene upside-down: many exports use Z-up, Isaac Sim is Y-up — rotate 180° around X
        if self.cfg.terrain.terrain_type == "usd" and self._terrain.terrain_prim_paths:
            from pxr import UsdGeom
            terrain_prim_path = self._terrain.terrain_prim_paths[0]
            stage = sim_utils.get_current_stage()
            prim = stage.GetPrimAtPath(terrain_prim_path)
            if prim.IsValid() and prim.IsA(UsdGeom.Xformable):
                sim_utils.standardize_xform_ops(prim, orientation=(0.0, 1.0, 0.0, 0.0))
        # clone and replicate (env_0 with Robot+NadirCamera is cloned to env_1, ...)
        self.scene.clone_environments(copy_from_source=False)

        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clone().clamp(-1.0, 1.0)
        self._thrust[:, 0, 2] = self.cfg.thrust_to_weight * self._robot_weight * (self._actions[:, 0] + 1.0) / 2.0
        self._moment[:, 0, :] = self.cfg.moment_scale * self._actions[:, 1:]

    def _apply_action(self):
        self._robot.permanent_wrench_composer.set_forces_and_torques(
            body_ids=self._body_id, forces=self._thrust, torques=self._moment
        )

    def _get_observations(self) -> dict:
        n = self.num_envs
        # Update camera poses so renderer sees them (Fabric→USD sync)
        if hasattr(self, "_nadir_camera") and self._nadir_camera._view is not None:
            if not getattr(self, "_nadir_sync_usd_done", False):
                self._nadir_camera._view._sync_usd_on_fabric_write = True
                self._nadir_sync_usd_done = True
            ob = self._nadir_offset_b.unsqueeze(0).expand(n, 3)
            qb = self._nadir_quat_b.unsqueeze(0).expand(n, 4)
            cam_pos_w = self._robot.data.root_pos_w + quat_apply(self._robot.data.root_quat_w, ob)
            cam_quat_w = quat_mul(self._robot.data.root_quat_w, qb)
            self._nadir_camera.set_world_poses(positions=cam_pos_w, orientations=cam_quat_w, convention="ros")
        if hasattr(self, "_forward_camera") and self._forward_camera._view is not None:
            if not getattr(self, "_forward_sync_usd_done", False):
                self._forward_camera._view._sync_usd_on_fabric_write = True
                self._forward_sync_usd_done = True
            ob = self._forward_offset_b.unsqueeze(0).expand(n, 3)
            qb = self._forward_quat_b.unsqueeze(0).expand(n, 4)
            cam_pos_w = self._robot.data.root_pos_w + quat_apply(self._robot.data.root_quat_w, ob)
            cam_quat_w = quat_mul(self._robot.data.root_quat_w, qb)
            self._forward_camera.set_world_poses(positions=cam_pos_w, orientations=cam_quat_w, convention="ros")
        desired_pos_b, _ = subtract_frame_transforms(
            self._robot.data.root_pos_w, self._robot.data.root_quat_w, self._desired_pos_w
        )
        obs = torch.cat(
            [
                self._robot.data.root_lin_vel_b,
                self._robot.data.root_ang_vel_b,
                self._robot.data.projected_gravity_b,
                desired_pos_b,
            ],
            dim=-1,
        )
        observations = {"policy": obs}
        observations["nadir_rgb"] = self._nadir_camera.data.output["rgb"].clone()
        observations["forward_rgb"] = self._forward_camera.data.output["rgb"].clone()
        if self._window is not None:
            if hasattr(self._window, "_nadir_image_plot"):
                self._window._nadir_image_plot.update_image(observations["nadir_rgb"][0].cpu().numpy())
            if hasattr(self._window, "_forward_image_plot"):
                self._window._forward_image_plot.update_image(observations["forward_rgb"][0].cpu().numpy())
        return observations

    def _get_rewards(self) -> torch.Tensor:
        lin_vel = torch.sum(torch.square(self._robot.data.root_lin_vel_b), dim=1)
        ang_vel = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)
        distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
        distance_to_goal_mapped = 1 - torch.tanh(distance_to_goal / 0.8)
        rewards = {
            "lin_vel": lin_vel * self.cfg.lin_vel_reward_scale * self.step_dt,
            "ang_vel": ang_vel * self.cfg.ang_vel_reward_scale * self.step_dt,
            "distance_to_goal": distance_to_goal_mapped * self.cfg.distance_to_goal_reward_scale * self.step_dt,
        }
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        # Logging
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        died = torch.logical_or(self._robot.data.root_pos_w[:, 2] < 0.1, self._robot.data.root_pos_w[:, 2] > 2.0)
        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        # Logging
        final_distance_to_goal = torch.linalg.norm(
            self._desired_pos_w[env_ids] - self._robot.data.root_pos_w[env_ids], dim=1
        ).mean()
        extras = dict()
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0
        self.extras["log"] = dict()
        self.extras["log"].update(extras)
        extras = dict()
        extras["Episode_Termination/died"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        extras["Metrics/final_distance_to_goal"] = final_distance_to_goal.item()
        self.extras["log"].update(extras)

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if len(env_ids) == self.num_envs:
            # Spread out the resets to avoid spikes in training when many environments reset at a similar time
            self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))

        self._actions[env_ids] = 0.0
        # Sample new commands
        self._desired_pos_w[env_ids, :2] = torch.zeros_like(self._desired_pos_w[env_ids, :2]).uniform_(-2.0, 2.0)
        self._desired_pos_w[env_ids, :2] += self._terrain.env_origins[env_ids, :2]
        self._desired_pos_w[env_ids, 2] = torch.zeros_like(self._desired_pos_w[env_ids, 2]).uniform_(0.5, 1.5)
        # Reset robot state
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        default_root_state = self._robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first time
        if debug_vis:
            if not hasattr(self, "goal_pos_visualizer"):
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.markers["cuboid"].size = (0.05, 0.05, 0.05)
                # -- goal pose
                marker_cfg.prim_path = "/Visuals/Command/goal_position"
                self.goal_pos_visualizer = VisualizationMarkers(marker_cfg)
            # set their visibility to true
            self.goal_pos_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pos_visualizer"):
                self.goal_pos_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # update the markers
        self.goal_pos_visualizer.visualize(self._desired_pos_w)
