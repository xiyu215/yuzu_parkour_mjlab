"""All 13 Extreme Parkour reward terms ported to mjlab EntityData and ContactSensor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.utils.lab_api.math import wrap_to_pi
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor
from parkour_mjlab.envs.mdp.parkours import ParkourEvent

if TYPE_CHECKING:
    from mjlab.managers.reward_manager import RewardTermCfg
    from parkour_mjlab.envs import ParkourManagerBasedRlEnv


class reward_feet_edge(ManagerTermBase):
    """Penalizes foot contacts landing on steep terrain edges (for terrain_levels > 3)."""

    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        self.contact_sensor: ContactSensor = env.scene[cfg.params["contact_sensor_name"]]
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset: Entity = env.scene[self.asset_cfg.name]
        self.parkour_event: ParkourEvent = env.parkour_manager.get_term(cfg.params["parkour_name"])

        site_ids, _ = self.asset.find_sites(("FL_foot", "FR_foot", "RL_foot", "RR_foot"))
        self._foot_site_ids = torch.tensor(site_ids, device=self.device, dtype=torch.long)
        self._last_contact = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)

        gen_cfg = env.scene.terrain.cfg.terrain_generator
        gen = self.parkour_event.terrain.terrain_generator_class
        assert gen_cfg is not None and gen is not None
        self.edge_masks = torch.as_tensor(gen.x_edge_maskes, device=self.device)
        self.tile_size = torch.tensor(gen_cfg.size, device=self.device)
        self.grid_shape = torch.tensor(self.edge_masks.shape[:2], device=self.device)
        self.intervals = torch.tensor(self.edge_masks.shape[2:], device=self.device) - 1

    def edges_at(self, xy: torch.Tensor) -> torch.Tensor:
        # Neighboring hfields each own an endpoint sample at their shared boundary.
        tile_xy = xy / self.tile_size + self.grid_shape * 0.5
        tile = tile_xy.floor().long().clamp_min(0).minimum(self.grid_shape - 1)
        pixel = ((tile_xy - tile) * self.intervals).round().long().clamp_min(0).minimum(self.intervals)
        on_map = ((tile_xy >= 0) & (tile_xy <= self.grid_shape)).all(dim=-1)
        return self.edge_masks[tile[..., 0], tile[..., 1], pixel[..., 0], pixel[..., 1]] & on_map

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._last_contact[env_ids] = False

    def __call__(
        self,
        env: ParkourManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg,
        contact_sensor_name: str,
        parkour_name: str,
    ) -> torch.Tensor:
        del env, asset_cfg, contact_sensor_name, parkour_name
        feet_pos_w = self.asset.data.site_pos_w[:, self._foot_site_ids, :]
        feet_at_edge = self.edges_at(feet_pos_w[..., :2])

        forces = self.contact_sensor.data.force
        assert forces is not None
        contact = torch.norm(forces, dim=-1) > 2.0
        contact_filt = torch.logical_or(contact, self._last_contact)
        self._last_contact = contact.clone()

        self.feet_at_edge = contact_filt & feet_at_edge
        return (self.parkour_event.terrain.terrain_levels > 3).float() * torch.sum(
            self.feet_at_edge.float(), dim=-1
        )


def reward_torques(
    env: ParkourManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.actuator_force), dim=1)


def reward_dof_error(
    env: ParkourManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)


def reward_hip_pos(
    env: ParkourManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(
        torch.square(
            asset.data.joint_pos[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )


def reward_ang_vel_xy(
    env: ParkourManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def _build_corridor_ray_mask(
    ray_sensor: RayCastSensor,
    device: str | torch.device,
    x_range: tuple[float, float] = (-0.30, 0.90),
    y_half_width: float = 0.30,
) -> torch.Tensor:
    """Boolean mask selecting overhead height_scanner rays along the robot's forward center corridor."""
    local_offsets, _ = ray_sensor.cfg.pattern.generate_rays(None, str(device))
    mask = (
        (local_offsets[:, 0] >= x_range[0] - 1e-4)
        & (local_offsets[:, 0] <= x_range[1] + 1e-4)
        & (torch.abs(local_offsets[:, 1]) <= y_half_width + 1e-4)
    )
    if not torch.any(mask):
        mask = torch.ones(local_offsets.shape[0], dtype=torch.bool, device=local_offsets.device)
    return mask.to(device=device)


def _min_corridor_terrain_z(ray_sensor: RayCastSensor, corridor_mask: torch.Tensor) -> torch.Tensor:
    """Minimum terrain height (world Z) inside the robot's center corridor; missed rays count as deep drop."""
    data = ray_sensor.data
    hit_z = data.hit_pos_w[:, corridor_mask, 2]
    miss = data.distances[:, corridor_mask] < 0.0
    eff_z = torch.where(miss, torch.full_like(hit_z, -2.0), hit_z)
    return torch.min(eff_z, dim=1).values


class reward_action_rate(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        self.previous_actions = torch.zeros(
            env.num_envs, 2, asset.num_joints, dtype=torch.float32, device=self.device
        )
        self.parkour_event: ParkourEvent | None = (
            env.parkour_manager.get_term(cfg.params["parkour_name"])
            if "parkour_name" in cfg.params
            else None
        )
        ray_name = cfg.params.get("ray_sensor_name")
        self.ray_sensor: RayCastSensor | None = (
            env.scene[ray_name] if ray_name and ray_name in env.scene.sensors else None
        )
        self._corridor_mask: torch.Tensor | None = (
            _build_corridor_ray_mask(self.ray_sensor, self.device)
            if self.ray_sensor is not None
            else None
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.previous_actions[env_ids, :, :] = 0.0

    def __call__(
        self,
        env: ParkourManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg,
        parkour_name: str | None = None,
        ray_sensor_name: str | None = None,
        gap_scale: float = 0.3,
        gap_z_thresh: float = -0.18,
    ) -> torch.Tensor:
        del asset_cfg, parkour_name, ray_sensor_name
        self.previous_actions[:, 0, :] = self.previous_actions[:, 1, :]
        self.previous_actions[:, 1, :] = env.action_manager.get_term("joint_pos").raw_actions
        rew = torch.norm(self.previous_actions[:, 1, :] - self.previous_actions[:, 0, :], dim=1)
        if self.parkour_event is not None and self.ray_sensor is not None and self._corridor_mask is not None:
            terrain_names = self.parkour_event.env_per_terrain_name[:, -1]
            is_gap = torch.from_numpy(terrain_names == "parkour_gap").to(self.device)
            near_gap = is_gap & (_min_corridor_terrain_z(self.ray_sensor, self._corridor_mask) < gap_z_thresh)
            rew = torch.where(near_gap, rew * gap_scale, rew)
        return rew


class reward_dof_acc(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        self.previous_joint_vel = torch.zeros(
            env.num_envs, 2, asset.num_joints, dtype=torch.float32, device=self.device
        )
        self.dt = env.step_dt

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.previous_joint_vel[env_ids, :, :] = 0.0

    def __call__(self, env: ParkourManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]
        self.previous_joint_vel[:, 0, :] = self.previous_joint_vel[:, 1, :]
        self.previous_joint_vel[:, 1, :] = asset.data.joint_vel
        return torch.sum(
            torch.square((self.previous_joint_vel[:, 1, :] - self.previous_joint_vel[:, 0, :]) / self.dt),
            dim=1,
        )


class reward_lin_vel_z(ManagerTermBase):
    """Spatially aware vertical-velocity penalty: strict on flat segments, relaxed only near gaps/pits."""

    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        self.asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        self.parkour_event: ParkourEvent = env.parkour_manager.get_term(cfg.params["parkour_name"])
        ray_name = cfg.params.get("ray_sensor_name", "height_scanner")
        self.ray_sensor: RayCastSensor | None = (
            env.scene[ray_name] if ray_name in env.scene.sensors else None
        )
        self._corridor_mask: torch.Tensor | None = (
            _build_corridor_ray_mask(self.ray_sensor, self.device)
            if self.ray_sensor is not None
            else None
        )

    def __call__(
        self,
        env: ParkourManagerBasedRlEnv,
        parkour_name: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        ray_sensor_name: str = "height_scanner",
        gap_z_thresh: float = -0.18,
        pit_z_thresh: float = -0.38,
    ) -> torch.Tensor:
        del env, parkour_name, asset_cfg, ray_sensor_name
        terrain_names = self.parkour_event.env_per_terrain_name[:, -1]
        base_rew = torch.square(self.asset.data.root_link_lin_vel_b[:, 2])

        is_gap = torch.from_numpy(terrain_names == "parkour_gap").to(self.device)
        is_stones = torch.from_numpy(terrain_names == "parkour").to(self.device)
        is_step_or_hurdle = torch.from_numpy(
            (terrain_names == "parkour_step") | (terrain_names == "parkour_hurdle")
        ).to(self.device)

        # Default multiplier is 1.0 (strict trotting on flat ground and flat runways).
        scale = torch.ones_like(base_rew)
        # Restore original 0.5 on hurdle/step so descending steps stays controlled.
        scale = torch.where(is_step_or_hurdle, torch.full_like(scale, 0.5), scale)

        if self.ray_sensor is not None and self._corridor_mask is not None:
            min_z = _min_corridor_terrain_z(self.ray_sensor, self._corridor_mask)
            # On parkour_gap: 1.0 on flat runway, 0.0 ONLY when a gap is in the forward center corridor.
            near_gap = is_gap & (min_z < gap_z_thresh)
            scale = torch.where(near_gap, torch.zeros_like(scale), scale)
            # On stepping stones: 0.6 on inclined stone (suppress hopping), 0.2 only when crossing a pit.
            near_pit = is_stones & (min_z < pit_z_thresh)
            scale = torch.where(is_stones, torch.full_like(scale, 0.6), scale)
            scale = torch.where(near_pit, torch.full_like(scale, 0.2), scale)
        else:
            scale = torch.where(is_gap, torch.zeros_like(scale), scale)
            scale = torch.where(is_stones, torch.full_like(scale, 0.5), scale)

        return base_rew * scale


def reward_orientation(
    env: ParkourManagerBasedRlEnv,
    parkour_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    parkour_deadzone: float = 0.18,
    parkour_scale: float = 1.5,
) -> torch.Tensor:
    """Flat orientation penalty plus ~25-deg deadzone anti-flip penalty on parkour terrains."""
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    terrain_names = parkour_event.env_per_terrain_name
    asset: Entity = env.scene[asset_cfg.name]
    tilt_sq = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    not_flat = torch.from_numpy((terrain_names != "parkour_flat")[:, -1]).to(env.device)
    parkour_pen = torch.clamp(tilt_sq - parkour_deadzone, min=0.0) * parkour_scale
    return torch.where(not_flat, parkour_pen, tilt_sq)


def reward_feet_stumble(
    env: ParkourManagerBasedRlEnv,
    contact_sensor_name: str,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene[contact_sensor_name]
    forces = contact_sensor.data.force
    assert forces is not None
    rew = torch.any(
        torch.norm(forces[:, :, :2], dim=2) > 4.0 * torch.abs(forces[:, :, 2]),
        dim=1,
    )
    return rew.float()


def reward_waypoint(env: ParkourManagerBasedRlEnv) -> torch.Tensor:
    """One unit of return per crossed waypoint after the reward manager applies dt."""
    parkour = env.parkour_manager.get_term("base_parkour")
    return parkour.goal_advanced.float() / env.step_dt


def reward_tracking_goal_vel(
    env: ParkourManagerBasedRlEnv,
    parkour_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    target_pos_rel = parkour_event.target_pos_rel
    target_vel = target_pos_rel / (torch.norm(target_pos_rel, dim=-1, keepdim=True) + 1e-5)
    cur_vel = asset.data.root_link_lin_vel_w[:, :2]
    proj_vel = torch.sum(target_vel * cur_vel, dim=-1)
    command_vel = env.command_manager.get_command("base_velocity")[:, 0]
    return torch.minimum(proj_vel, command_vel) / (command_vel + 1e-5)


def reward_tracking_yaw(
    env: ParkourManagerBasedRlEnv,
    parkour_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.root_link_quat_w
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    return torch.exp(-torch.abs(wrap_to_pi(parkour_event.target_yaw - yaw)))


class reward_delta_torques(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        self.asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        self.previous_torque = torch.zeros(
            env.num_envs, 2, self.asset.num_joints, dtype=torch.float32, device=self.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.previous_torque[env_ids, :, :] = 0.0

    def __call__(self, env: ParkourManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        del env, asset_cfg
        self.previous_torque[:, 0, :] = self.previous_torque[:, 1, :]
        self.previous_torque[:, 1, :] = self.asset.data.actuator_force
        return torch.sum(torch.square(self.previous_torque[:, 1, :] - self.previous_torque[:, 0, :]), dim=1)


def reward_collision(
    env: ParkourManagerBasedRlEnv,
    contact_sensor_name: str,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene[contact_sensor_name]
    forces = contact_sensor.data.force
    assert forces is not None
    return torch.sum((torch.norm(forces, dim=-1) > 0.1).float(), dim=1)


def reward_action_limit(
    env: ParkourManagerBasedRlEnv,
    limit: float = 4.0,
) -> torch.Tensor:
    """Quadratic penalty on unclipped policy actions exceeding safe range [-limit, limit]."""
    action_term = env.action_manager.get_term("joint_pos")
    raw = getattr(action_term, "unclipped_actions", action_term.raw_actions)
    excess = torch.clamp(torch.abs(raw) - limit, min=0.0)
    return torch.sum(torch.square(excess), dim=1)


def reward_excess_speed(
    env: ParkourManagerBasedRlEnv,
    parkour_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    speed_margin: float = 0.5,
    min_cap: float = 1.35,
) -> torch.Tensor:
    """Penalizes runaway overspeed above max(command_vel + speed_margin, min_cap) while preserving jump momentum."""
    asset: Entity = env.scene[asset_cfg.name]
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    target_pos_rel = parkour_event.target_pos_rel
    target_vel = target_pos_rel / (torch.norm(target_pos_rel, dim=-1, keepdim=True) + 1e-5)
    cur_vel = asset.data.root_link_lin_vel_w[:, :2]
    proj_vel = torch.sum(target_vel * cur_vel, dim=-1)
    command_vel = env.command_manager.get_command("base_velocity")[:, 0]
    cap = torch.clamp(command_vel + speed_margin, min=min_cap)
    excess = torch.clamp(proj_vel - cap, min=0.0)
    return torch.square(excess)


class reward_feet_in_gap(ManagerTermBase):
    """Heavily penalizes feet descending into gaps (parkour_gap) or pits (parkour stepping stones)."""

    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        self.asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        self.parkour_event: ParkourEvent = env.parkour_manager.get_term(cfg.params["parkour_name"])
        site_ids, _ = self.asset.find_sites(("FL_foot", "FR_foot", "RL_foot", "RR_foot"))
        self._foot_site_ids = torch.tensor(site_ids, device=self.device, dtype=torch.long)

    def __call__(
        self,
        env: ParkourManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg,
        parkour_name: str,
        gap_z_thresh: float = -0.15,
        pit_z_thresh: float = -0.40,
    ) -> torch.Tensor:
        del env, asset_cfg, parkour_name
        foot_z = self.asset.data.site_pos_w[:, self._foot_site_ids, 2]
        terrain_names = self.parkour_event.env_per_terrain_name[:, -1]
        is_gap = torch.from_numpy(terrain_names == "parkour_gap").to(self.device)[:, None]
        is_pit = torch.from_numpy(terrain_names == "parkour").to(self.device)[:, None]
        in_gap = is_gap & (foot_z < gap_z_thresh)
        in_pit = is_pit & (foot_z < pit_z_thresh)
        return torch.sum((in_gap | in_pit).float(), dim=-1)
