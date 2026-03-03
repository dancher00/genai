# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# DistrictPatrol: Isaac-Quadcopter-Direct-v0 + World USD + cameras.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from pathlib import Path

import numpy as np
import gymnasium as gym
import torch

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

# Path to street USD scene relative to repo root
_REPO_ROOT = Path(__file__).resolve().parents[6]
WORLD_STREET_USD_PATH = str(_REPO_ROOT / "World" / "lowpoly_street_free2.usdc")


class QuadcopterEnvWindow(BaseEnvWindow):
    """Window manager for the Quadcopter environment."""

    def __init__(self, env: QuadcopterEnv, window_name: str = "IsaacLab"):
        """Initialize the window."""
        import omni.ui
        import isaacsim
        super().__init__(env, window_name)
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    self._create_debug_vis_ui_element("targets", self.env)
            _ph = np.zeros((128, 128, 3), dtype=np.uint8)
            _ph[:] = 40
            style = isaacsim.gui.components.ui_utils.get_style()
            for title, key, h in [("Nadir", "_nadir_image_plot", 200), ("Forward", "_forward_image_plot", 200)]:
                frame = omni.ui.CollapsableFrame(title=title + " camera", width=omni.ui.Fraction(1), height=0, collapsed=False, style=style)
                with frame:
                    plot = ImagePlot(image=_ph.copy(), label="RGB", widget_height=h)
                    for attr, val in [("_show_min_max", False), ("_unit_scale", 1.0), ("_unit_name", ""), ("_enabled_min_max", False), ("_min_value", 0.0), ("_max_value", 1.0)]:
                        if not hasattr(plot, attr):
                            setattr(plot, attr, val)
                    setattr(self, key, plot)
            _ph_tp = np.zeros((256, 256, 3), dtype=np.uint8)
            _ph_tp[:] = 40
            frame_tp = omni.ui.CollapsableFrame(title="Third-person camera", width=omni.ui.Fraction(1), height=0, collapsed=False, style=style)
            with frame_tp:
                plot_tp = ImagePlot(image=_ph_tp.copy(), label="RGB", widget_height=300)
                for attr, val in [("_show_min_max", False), ("_unit_scale", 1.0), ("_unit_name", ""), ("_enabled_min_max", False), ("_min_value", 0.0), ("_max_value", 1.0)]:
                    if not hasattr(plot_tp, attr):
                        setattr(plot_tp, attr, val)
                self._third_person_image_plot = plot_tp


@configclass
class QuadcopterEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 100.0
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

    # scene (clone_in_fabric=False when using cameras)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )

    # robot
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    thrust_to_weight = 1.9
    moment_scale = 0.01

    enable_cameras: bool = True

    nadir_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/NadirCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, -0.02), rot=(0.0, 1.0, 0.0, 0.0), convention="ros"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)),
        width=128, height=128, update_latest_camera_pose=True,
    )
    forward_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/ForwardCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.02, 0.0, 0.0), rot=(0.5, -0.5, -0.5, 0.5), convention="ros"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)),
        width=128, height=128, update_latest_camera_pose=True,
    )
    third_person_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/ThirdPersonCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="ros"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 100.0)),
        width=256, height=256, update_latest_camera_pose=True,
    )

    # reward scales
    lin_vel_reward_scale = -0.05
    ang_vel_reward_scale = -0.06
    # Shaped: A*exp(-(d/25)²) + B*(1-tanh(d/0.8))
    distance_exp_weight = 12.5
    distance_tanh_weight = 12.5
    distance_exp_scale = 25.0
    distance_tanh_scale = 0.8
    distance_to_goal_reward_scale = 1.0  # общий множитель на distance reward
    # Sparse (точная): бонус за точное попадание в цель
    goal_tolerance = 0.05  # расстояние до цели (м) — бонус когда d < tolerance
    goal_bonus_scale = 10.0  # вес sparse-терма
    # Goal sampling range (when not fixed): XY in [-goal_range_xy, goal_range_xy], Z in [goal_range_z_low, goal_range_z_high]
    goal_range_xy = 50.0
    goal_range_z_low = 0.5
    goal_range_z_high = 15.0
    death_z_max = 15.0


class QuadcopterEnv(DirectRLEnv):
    cfg: QuadcopterEnvCfg

    def __init__(self, cfg: QuadcopterEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        if cfg.enable_cameras:
            h_n, w_n = cfg.nadir_camera.height, cfg.nadir_camera.width
            h_f, w_f = cfg.forward_camera.height, cfg.forward_camera.width
            h_tp, w_tp = cfg.third_person_camera.height, cfg.third_person_camera.width
            self.single_observation_space["nadir_rgb"] = gym.spaces.Box(low=0, high=255, shape=(h_n, w_n, 3), dtype=np.uint8)
            self.single_observation_space["forward_rgb"] = gym.spaces.Box(low=0, high=255, shape=(h_f, w_f, 3), dtype=np.uint8)
            self.single_observation_space["third_person_rgb"] = gym.spaces.Box(low=0, high=255, shape=(h_tp, w_tp, 3), dtype=np.uint8)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)

        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._desired_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._fixed_goal_w = None  # Fixed goal in world coordinates (set via set_goal())
        self._last_observations = None  # Used by play.py to read third_person_rgb for video

        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in ["lin_vel", "ang_vel", "distance_to_goal", "goal_bonus"]
        }
        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()

        self.set_debug_vis(self.cfg.debug_vis)

        if cfg.enable_cameras:
            self._nadir_offset_b = torch.tensor([0.0, 0.0, -0.02], device=self.device, dtype=torch.float32)
            self._nadir_quat_b = torch.tensor([0.0, 1.0, 0.0, 0.0], device=self.device, dtype=torch.float32)
            self._forward_offset_b = torch.tensor([0.02, 0.0, 0.0], device=self.device, dtype=torch.float32)
            self._forward_quat_b = torch.tensor([0.5, -0.5, -0.5, 0.5], device=self.device, dtype=torch.float32)
            self._third_person_offset_b = torch.tensor([-2.0, 0.5, 1.5], device=self.device, dtype=torch.float32)
            _d = -self._third_person_offset_b / (torch.linalg.norm(self._third_person_offset_b) + 1e-8)
            _a = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32)
            _c = torch.linalg.cross(_a, _d)
            _q = torch.stack([1.0 + (_a * _d).sum(), _c[0], _c[1], _c[2]])
            self._third_person_quat_b = (_q / (torch.linalg.norm(_q) + 1e-8)).to(torch.float32)

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        if self.cfg.enable_cameras:
            self._nadir_camera = TiledCamera(self.cfg.nadir_camera)
            self.scene.sensors["nadir_camera"] = self._nadir_camera
            self._forward_camera = TiledCamera(self.cfg.forward_camera)
            self.scene.sensors["forward_camera"] = self._forward_camera
            self._third_person_camera = TiledCamera(self.cfg.third_person_camera)
            self.scene.sensors["third_person_camera"] = self._third_person_camera

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        if self.cfg.terrain.terrain_type == "usd" and getattr(self._terrain, "terrain_prim_paths", None):
            from pxr import UsdGeom
            stage = sim_utils.get_current_stage()
            prim = stage.GetPrimAtPath(self._terrain.terrain_prim_paths[0])
            if prim.IsValid() and prim.IsA(UsdGeom.Xformable):
                sim_utils.standardize_xform_ops(prim, orientation=(0.0, 1.0, 0.0, 0.0))
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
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
        if self.cfg.enable_cameras and hasattr(self, "_nadir_camera") and getattr(self._nadir_camera, "_view", None) is not None:
            if not getattr(self, "_nadir_sync_usd_done", False):
                self._nadir_camera._view._sync_usd_on_fabric_write = True
                self._nadir_sync_usd_done = True
            ob = self._nadir_offset_b.unsqueeze(0).expand(n, 3)
            qb = self._nadir_quat_b.unsqueeze(0).expand(n, 4)
            self._nadir_camera.set_world_poses(
                positions=self._robot.data.root_pos_w + quat_apply(self._robot.data.root_quat_w, ob),
                orientations=quat_mul(self._robot.data.root_quat_w, qb), convention="ros"
            )
        if self.cfg.enable_cameras and hasattr(self, "_forward_camera") and getattr(self._forward_camera, "_view", None) is not None:
            if not getattr(self, "_forward_sync_usd_done", False):
                self._forward_camera._view._sync_usd_on_fabric_write = True
                self._forward_sync_usd_done = True
            ob = self._forward_offset_b.unsqueeze(0).expand(n, 3)
            qb = self._forward_quat_b.unsqueeze(0).expand(n, 4)
            self._forward_camera.set_world_poses(
                positions=self._robot.data.root_pos_w + quat_apply(self._robot.data.root_quat_w, ob),
                orientations=quat_mul(self._robot.data.root_quat_w, qb), convention="ros"
            )
        if self.cfg.enable_cameras and hasattr(self, "_third_person_camera") and getattr(self._third_person_camera, "_view", None) is not None:
            if not getattr(self, "_third_person_sync_usd_done", False):
                self._third_person_camera._view._sync_usd_on_fabric_write = True
                self._third_person_sync_usd_done = True
            ob = self._third_person_offset_b.unsqueeze(0).expand(n, 3)
            qb = self._third_person_quat_b.unsqueeze(0).expand(n, 4)
            self._third_person_camera.set_world_poses(
                positions=self._robot.data.root_pos_w + quat_apply(self._robot.data.root_quat_w, ob),
                orientations=quat_mul(self._robot.data.root_quat_w, qb), convention="ros"
            )
        desired_pos_b, _ = subtract_frame_transforms(
            self._robot.data.root_pos_w, self._robot.data.root_quat_w, self._desired_pos_w
        )
        obs = torch.cat([
            self._robot.data.root_lin_vel_b,
            self._robot.data.root_ang_vel_b,
            self._robot.data.projected_gravity_b,
            desired_pos_b,
        ], dim=-1)
        observations = {"policy": obs}
        if self.cfg.enable_cameras:
            observations["nadir_rgb"] = self._nadir_camera.data.output["rgb"].clone()
            observations["forward_rgb"] = self._forward_camera.data.output["rgb"].clone()
            observations["third_person_rgb"] = self._third_person_camera.data.output["rgb"].clone()
            if self._window is not None:
                if hasattr(self._window, "_nadir_image_plot"):
                    self._window._nadir_image_plot.update_image(observations["nadir_rgb"][0].cpu().numpy())
                if hasattr(self._window, "_forward_image_plot"):
                    self._window._forward_image_plot.update_image(observations["forward_rgb"][0].cpu().numpy())
                if hasattr(self._window, "_third_person_image_plot"):
                    self._window._third_person_image_plot.update_image(np.rot90(observations["third_person_rgb"][0].cpu().numpy(), k=-1, axes=(0, 1)))
        self._last_observations = observations
        return observations

    def _get_rewards(self) -> torch.Tensor:
        lin_vel = torch.sum(torch.square(self._robot.data.root_lin_vel_b), dim=1)
        ang_vel = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)
        delta = self._desired_pos_w - self._robot.data.root_pos_w
        distance_to_goal = torch.linalg.norm(delta, dim=1)
        # Shaped: A*exp(-(d/25)²) + B*(1-tanh(d/0.8))
        exp_term = torch.exp(-(distance_to_goal / self.cfg.distance_exp_scale) ** 2)
        tanh_term = 1.0 - torch.tanh(distance_to_goal / self.cfg.distance_tanh_scale)
        distance_to_goal_mapped = (
            self.cfg.distance_exp_weight * exp_term + self.cfg.distance_tanh_weight * tanh_term
        )
        # Sparse: точная часть — бонус за точное попадание в цель
        at_goal = distance_to_goal < self.cfg.goal_tolerance
        goal_bonus = at_goal.float() * self.cfg.goal_bonus_scale * self.step_dt
        rewards = {
            "lin_vel": lin_vel * self.cfg.lin_vel_reward_scale * self.step_dt,
            "ang_vel": ang_vel * self.cfg.ang_vel_reward_scale * self.step_dt,
            "distance_to_goal": distance_to_goal_mapped * self.cfg.distance_to_goal_reward_scale * self.step_dt,
            "goal_bonus": goal_bonus,
        }
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        # Logging
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        died = torch.logical_or(
            self._robot.data.root_pos_w[:, 2] < 0.1,
            self._robot.data.root_pos_w[:, 2] > self.cfg.death_z_max,
        )
        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            resets = self._robot._ALL_INDICES
        elif len(env_ids) == self.num_envs:
            resets = self._robot._ALL_INDICES
        else:
            resets = env_ids

        final_distance_to_goal = torch.linalg.norm(
            self._desired_pos_w[resets] - self._robot.data.root_pos_w[resets], dim=1
        ).mean()
        extras = dict()
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][resets])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][resets] = 0.0
        self.extras["log"] = dict()
        self.extras["log"].update(extras)
        extras = dict()
        extras["Episode_Termination/died"] = torch.count_nonzero(self.reset_terminated[resets]).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[resets]).item()
        extras["Metrics/final_distance_to_goal"] = final_distance_to_goal.item()
        self.extras["log"].update(extras)

        self._robot.reset(resets)
        super()._reset_idx(resets)
        if len(resets) == self.num_envs:
            self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))

        self._actions[resets] = 0.0
        if self._fixed_goal_w is not None:
            goal_world = torch.tensor(self._fixed_goal_w, device=self.device, dtype=torch.float32)
            self._desired_pos_w[resets] = goal_world.unsqueeze(0).expand(len(resets), 3) - self._terrain.env_origins[resets]
        else:
            rxy = self.cfg.goal_range_xy
            rz_lo, rz_hi = self.cfg.goal_range_z_low, self.cfg.goal_range_z_high
            self._desired_pos_w[resets, :2] = torch.zeros_like(self._desired_pos_w[resets, :2]).uniform_(-rxy, rxy)
            self._desired_pos_w[resets, :2] += self._terrain.env_origins[resets, :2]
            self._desired_pos_w[resets, 2] = torch.zeros_like(self._desired_pos_w[resets, 2]).uniform_(rz_lo, rz_hi)
        joint_pos = self._robot.data.default_joint_pos[resets]
        joint_vel = self._robot.data.default_joint_vel[resets]
        default_root_state = self._robot.data.default_root_state[resets]
        default_root_state[:, :3] += self._terrain.env_origins[resets]
        self._robot.write_root_pose_to_sim(default_root_state[:, :7], resets)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], resets)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, resets)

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

    def set_goal(self, goal_pos: tuple[float, float, float] | list[float], env_id: int = 0):
        """Set the goal position for a specific environment (for play with --goal_x/y/z).
        
        Args:
            goal_pos: Goal position in world coordinates (x, y, z).
            env_id: Environment ID (default 0). If set_goal is called, the goal will be fixed
                    for all environments and persist across resets.
        """
        if env_id >= self.num_envs:
            raise ValueError(f"env_id {env_id} is out of range (num_envs={self.num_envs})")
        # Store fixed goal in world coordinates
        self._fixed_goal_w = tuple(goal_pos)
        # Set goal for the specified env (and will be applied to all on reset)
        goal_tensor = torch.tensor(goal_pos, device=self.device, dtype=torch.float32)
        self._desired_pos_w[env_id] = goal_tensor - self._terrain.env_origins[env_id]
        # Also set for all other envs if needed (for consistency)
        if self.num_envs > 1:
            for eid in range(self.num_envs):
                self._desired_pos_w[eid] = goal_tensor - self._terrain.env_origins[eid]