"""Parkour observation terms ported to mjlab (RayCastSensor, CameraSensor, ContactSensor, MjModel)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torchvision

from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import CameraSensor, ContactSensor, RayCastSensor
from mjlab.utils.lab_api.math import euler_xyz_from_quat, wrap_to_pi
from parkour_mjlab.envs.mdp.parkours import ParkourEvent

if TYPE_CHECKING:
    from mjlab.managers.observation_manager import ObservationTermCfg
    from parkour_mjlab.envs import ParkourManagerBasedRlEnv


class ExtremeParkourObservations(ManagerTermBase):
    """Concatenates proprioception (53), height scan (132), priv_explicit (9), priv_latent (29), and history (10*53)."""

    def __init__(self, cfg: ObservationTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        self.env = env
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset: Entity = env.scene[self.asset_cfg.name]
        self.contact_sensor: ContactSensor = env.scene[cfg.params["contact_sensor_name"]]
        self.ray_sensor: RayCastSensor = env.scene[cfg.params["ray_sensor_name"]]
        self.parkour_event: ParkourEvent = env.parkour_manager.get_term(cfg.params["parkour_name"])
        self.history_length: int = int(cfg.params["history_length"])

        self._obs_history_buffer = torch.zeros(
            self.num_envs, self.history_length, 53, device=self.device, dtype=torch.float32
        )
        self.delta_yaw = torch.zeros(self.num_envs, device=self.device)
        self.delta_next_yaw = torch.zeros(self.num_envs, device=self.device)
        self.measured_heights = torch.zeros(self.num_envs, 132, device=self.device)
        self._last_contact = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)

        # Resolve global MuJoCo indices for privileged physics parameters.
        base_local_ids, _ = self.asset.find_bodies("base")
        self._base_body_id = int(self.asset.indexing.body_ids[base_local_ids[0]].item())
        foot_local_ids, _ = self.asset.find_geoms(("FL", "FR", "RL", "RR"))
        self._foot_geom_id = int(self.asset.indexing.geom_ids[foot_local_ids[0]].item())

        # Cache default mass/friction/gains for privileged latent normalization.
        self._default_kp = self._get_actuator_kp().clone()
        self._default_kd = self._get_actuator_kd().clone()

    def _get_actuator_kp(self) -> torch.Tensor:
        return torch.cat([motor.stiffness for motor in self.asset.actuators], dim=1)

    def _get_actuator_kd(self) -> torch.Tensor:
        return torch.cat([motor.damping for motor in self.asset.actuators], dim=1)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._obs_history_buffer[env_ids, :, :] = 0.0
        self._last_contact[env_ids, :] = False

    def post_sense_reset(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        _, _, yaw = euler_xyz_from_quat(self.asset.data.root_link_quat_w[env_ids])
        self.delta_yaw[env_ids] = wrap_to_pi(self.parkour_event.target_yaw[env_ids] - yaw)
        self.delta_next_yaw[env_ids] = wrap_to_pi(self.parkour_event.next_target_yaw[env_ids] - yaw)
        self.measured_heights[env_ids] = self._get_heights()[env_ids]

    def __call__(
        self,
        env: ParkourManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg,
        contact_sensor_name: str,
        ray_sensor_name: str,
        parkour_name: str,
        history_length: int,
    ) -> torch.Tensor:
        del asset_cfg, contact_sensor_name, ray_sensor_name, parkour_name, history_length

        terrain_names = self.parkour_event.env_per_terrain_name
        is_not_flat = (terrain_names != "parkour_flat").astype(np.float32)
        env_idx_tensor = torch.from_numpy(is_not_flat).to(device=self.device, dtype=torch.float32)
        invert_env_idx_tensor = 1.0 - env_idx_tensor

        roll, pitch, yaw = euler_xyz_from_quat(self.asset.data.root_link_quat_w)
        imu_obs = torch.stack((wrap_to_pi(roll), wrap_to_pi(pitch)), dim=1)

        if env.common_step_counter % 5 == 0:
            self.delta_yaw = wrap_to_pi(self.parkour_event.target_yaw - yaw)
            self.delta_next_yaw = wrap_to_pi(self.parkour_event.next_target_yaw - yaw)
            self.measured_heights = self._get_heights()

        commands = env.command_manager.get_command("base_velocity")
        action_term = env.action_manager.get_term("joint_pos")
        last_action = action_term.action_history_buf[:, -1]

        obs_buf = torch.cat(
            (
                self.asset.data.root_link_ang_vel_b * 0.25,  # 3
                imu_obs,  # 2
                0.0 * self.delta_yaw[:, None],  # 1
                self.delta_yaw[:, None],  # 1
                self.delta_next_yaw[:, None],  # 1
                0.0 * commands[:, 0:2],  # 2
                commands[:, 0:1],  # 1
                env_idx_tensor,  # 1
                invert_env_idx_tensor,  # 1
                self.asset.data.joint_pos - self.asset.data.default_joint_pos,  # 12
                self.asset.data.joint_vel * 0.05,  # 12
                last_action,  # 12
                self._get_contact_fill(),  # 4
            ),
            dim=-1,
        )  # total = 53

        priv_explicit = self._get_priv_explicit()  # 9
        priv_latent = self._get_priv_latent()  # 29

        observations = torch.cat(
            [
                obs_buf,
                self.measured_heights,
                priv_explicit,
                priv_latent,
                self._obs_history_buffer.reshape(self.num_envs, -1),
            ],
            dim=-1,
        )

        hist_frame = obs_buf.clone()
        hist_frame[:, 6:8] = 0.0
        self._obs_history_buffer = torch.where(
            (env.episode_length_buf <= 1)[:, None, None],
            torch.stack([hist_frame] * self.history_length, dim=1),
            torch.cat([self._obs_history_buffer[:, 1:], hist_frame.unsqueeze(1)], dim=1),
        )
        return observations

    def _get_contact_fill(self) -> torch.Tensor:
        # ContactSensor with reduce="netforce" gives force [B, 4, 3].
        forces = self.contact_sensor.data.force
        assert forces is not None
        contact = torch.norm(forces, dim=-1) > 2.0
        contact_filt = torch.logical_or(contact, self._last_contact)
        self._last_contact = contact.clone()
        return contact_filt.float() - 0.5

    def _get_priv_explicit(self) -> torch.Tensor:
        base_lin_vel = self.asset.data.root_link_lin_vel_b
        return torch.cat((base_lin_vel * 2.0, 0.0 * base_lin_vel, 0.0 * base_lin_vel), dim=-1)

    def _get_priv_latent(self) -> torch.Tensor:
        m = self.env.sim.model
        # body_mass: [B, nbody] or [1, nbody]
        bm = m.body_mass
        if bm.ndim == 2 and bm.shape[0] == self.num_envs:
            body_mass = bm[:, self._base_body_id : self._base_body_id + 1]
        else:
            body_mass = bm.reshape(-1)[self._base_body_id].view(1, 1).expand(self.num_envs, 1)

        # body_ipos: [B, nbody, 3] or [1, nbody, 3]
        bip = m.body_ipos
        if bip.ndim == 3 and bip.shape[0] == self.num_envs:
            body_com = bip[:, self._base_body_id, :]
        else:
            body_com = bip.reshape(-1, 3)[self._base_body_id].view(1, 3).expand(self.num_envs, 3)

        # geom_friction: [B, ngeom, 3] or [1, ngeom, 3]
        gf = m.geom_friction
        if gf.ndim == 3 and gf.shape[0] == self.num_envs:
            friction = gf[:, self._foot_geom_id, 0:1]
        else:
            friction = gf.reshape(-1, 3)[self._foot_geom_id, 0].view(1, 1).expand(self.num_envs, 1)

        kp_ratio = (self._get_actuator_kp() / torch.clamp(self._default_kp, min=1e-5)) - 1.0
        kd_ratio = (self._get_actuator_kd() / torch.clamp(self._default_kd, min=1e-5)) - 1.0

        return torch.cat(
            (
                body_mass.to(self.device),
                body_com.to(self.device),
                friction.to(self.device),
                kp_ratio,
                kd_ratio,
            ),
            dim=-1,
        )

    def _get_heights(self) -> torch.Tensor:
        data = self.ray_sensor.data
        base_z = self.asset.data.root_link_pos_w[:, 2:3]
        hit_z = data.hit_pos_w[..., 2]
        # Replace misses (distances < 0) with far below base so height diff clips to +1.0.
        miss_mask = data.distances < 0.0
        diff = torch.where(miss_mask, torch.ones_like(hit_z), base_z - hit_z - 0.3)
        return torch.clip(diff, -1.0, 1.0)


class image_features(ManagerTermBase):
    """Depth camera observation preprocessor producing (B, 58, 87) normalized depth images."""

    def __init__(self, cfg: ObservationTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        self.camera_sensor: CameraSensor = env.scene[cfg.params["camera_sensor_name"]]
        self.clipping_range: float = float(cfg.params.get("max_distance", 2.0))
        resized = cfg.params["resize"]
        self.buffer_len: int = int(cfg.params["buffer_len"])
        self.resize_transform = torchvision.transforms.Resize(
            (resized[0], resized[1]),
            interpolation=torchvision.transforms.InterpolationMode.BICUBIC,
        ).to(env.device)
        self.depth_buffer = torch.zeros(
            self.num_envs, self.buffer_len, resized[0], resized[1], device=self.device, dtype=torch.float32
        )
        # Precompute planar-Z -> Euclidean distance_to_camera factor for MuJoCo pinhole camera.
        cam_h = int(self.camera_sensor.cfg.height)
        cam_w = int(self.camera_sensor.cfg.width)
        fovy_deg = float(self.camera_sensor.cfg.fovy or 58.0)
        tan_half_y = float(np.tan(np.deg2rad(fovy_deg) * 0.5))
        tan_half_x = tan_half_y * (cam_w / cam_h)
        yy = torch.linspace(1.0, -1.0, cam_h, device=self.device) * tan_half_y
        xx = torch.linspace(-1.0, 1.0, cam_w, device=self.device) * tan_half_x
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        self._z_to_dist = torch.sqrt(1.0 + gx * gx + gy * gy).unsqueeze(0)  # (1, H, W)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        # 瀹為檯濉厖鎺ㄨ繜鍒?sim.sense() 涔嬪悗鐨?post_sense_reset锛岄伩鍏嶈鍙栨湭娓叉煋/鏃у洖鍚堟繁搴﹀抚
        pass

    def post_sense_reset(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        depth = self._read_and_process_depth()
        self.depth_buffer[env_ids] = depth[env_ids].unsqueeze(1).expand(-1, self.buffer_len, -1, -1)

    def __call__(
        self,
        env: ParkourManagerBasedRlEnv,
        camera_sensor_name: str,
        resize: tuple[int, int],
        buffer_len: int,
        max_distance: float = 2.0,
    ) -> torch.Tensor:
        del camera_sensor_name, resize, buffer_len, max_distance
        if env.common_step_counter % 5 == 0:
            processed = self._read_and_process_depth()
            self.depth_buffer = torch.cat(
                [self.depth_buffer[:, 1:], processed.unsqueeze(1)], dim=1
            )
        return self.depth_buffer[:, -2]

    def _read_and_process_depth(self) -> torch.Tensor:
        raw = self.camera_sensor.data.depth
        assert raw is not None, "CameraSensor must have 'depth' in data_types"
        # [B, H, W, 1] -> [B, H, W]
        depth = raw.squeeze(-1).clone().contiguous()
        # MuJoCo Warp returns 0.0 (or non-finite) for sky/miss pixels.
        # Match IsaacLab depth_clipping_behavior='max' by mapping misses to clipping_range (far).
        invalid = (~torch.isfinite(depth)) | (depth <= 0.0)
        # Convert planar Z-depth to Euclidean ray distance_to_camera.
        depth = depth * self._z_to_dist
        depth = torch.where(invalid, torch.full_like(depth, self.clipping_range), depth)
        depth = torch.clamp(depth, 0.0, self.clipping_range)
        # Crop edges matching IsaacLab_Parkour ([:-2, 4:-4]).
        depth = depth[:, :-2, 4:-4]
        depth = self.resize_transform(depth)
        depth = depth / self.clipping_range - 0.5
        return depth


class obervation_delta_yaw_ok(ManagerTermBase):
    """Boolean flag indicating whether heading error to current parkour goal is below threshold."""

    def __init__(self, cfg: ObservationTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        self.delta_yaw = torch.zeros(self.num_envs, device=self.device)

    def post_sense_reset(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        parkour_event: ParkourEvent = self._env.parkour_manager.get_term(self.cfg.params["parkour_name"])
        asset: Entity = self._env.scene["robot"]
        _, _, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w[env_ids])
        self.delta_yaw[env_ids] = wrap_to_pi(parkour_event.target_yaw[env_ids] - yaw)

    def __call__(
        self,
        env: ParkourManagerBasedRlEnv,
        parkour_name: str,
        threshold: float,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        if env.common_step_counter % 5 == 0:
            parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
            asset: Entity = env.scene[asset_cfg.name]
            _, _, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
            self.delta_yaw = wrap_to_pi(parkour_event.target_yaw - yaw)
        return (torch.abs(self.delta_yaw) < threshold).float().unsqueeze(-1)
