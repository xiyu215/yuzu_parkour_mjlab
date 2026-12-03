"""All 13 Extreme Parkour reward terms ported to mjlab EntityData and ContactSensor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.utils.lab_api.math import wrap_to_pi
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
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


class reward_action_rate(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        self.previous_actions = torch.zeros(
            env.num_envs, 2, asset.num_joints, dtype=torch.float32, device=self.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.previous_actions[env_ids, :, :] = 0.0

    def __call__(self, env: ParkourManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        del asset_cfg
        self.previous_actions[:, 0, :] = self.previous_actions[:, 1, :]
        self.previous_actions[:, 1, :] = env.action_manager.get_term("joint_pos").raw_actions
        return torch.norm(self.previous_actions[:, 1, :] - self.previous_actions[:, 0, :], dim=1)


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


def reward_lin_vel_z(
    env: ParkourManagerBasedRlEnv,
    parkour_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    terrain_names = parkour_event.env_per_terrain_name[:, -1]
    asset: Entity = env.scene[asset_cfg.name]
    rew = torch.square(asset.data.root_link_lin_vel_b[:, 2])
    not_flat = torch.from_numpy(terrain_names != "parkour_flat").to(env.device)
    is_gap = torch.from_numpy(terrain_names == "parkour_gap").to(env.device)
    # Keep strict vertical-velocity penalty on flat, relax on general parkour, and zero on gap to encourage crisp jumping.
    rew = torch.where(not_flat, rew * 0.25, rew)
    rew = torch.where(is_gap, torch.zeros_like(rew), rew)
    return rew


def reward_orientation(
    env: ParkourManagerBasedRlEnv,
    parkour_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    terrain_names = parkour_event.env_per_terrain_name
    asset: Entity = env.scene[asset_cfg.name]
    rew = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    not_flat = torch.from_numpy((terrain_names != "parkour_flat")[:, -1]).to(env.device)
    rew = torch.where(not_flat, torch.zeros_like(rew), rew)
    return rew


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
