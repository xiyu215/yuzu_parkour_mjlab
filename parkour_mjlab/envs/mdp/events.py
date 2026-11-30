"""Parkour reset and perturbation events ported to mjlab."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from parkour_mjlab.envs import ParkourManagerBasedRlEnv


def reset_root_state(
    env: ParkourManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    offset: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Spawn robot at the start platform of its assigned sub-terrain (env_origin.x - size_y - offset)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if len(env_ids) == 0:
        return

    asset: Entity = env.scene[asset_cfg.name]
    root_states = asset.data.default_root_state[env_ids].clone()

    assert env.scene.terrain is not None
    assert env.scene.terrain.env_origins is not None
    assert env.scene.terrain.cfg.terrain_generator is not None

    origins = env.scene.terrain.env_origins[env_ids].clone()
    # Match IsaacLab parkour spawn: start platform is at z=0 (terrain_origins[:,2] holds center max height).
    origins[:, 0] -= env.scene.terrain.cfg.terrain_generator.size[1] + offset
    origins[:, 2] = 0.0
    root_states[:, 0:3] += origins

    asset.write_root_state_to_sim(root_states, env_ids=env_ids)


def reset_joints_by_scale(
    env: ParkourManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    position_range: tuple[float, float] = (0.95, 1.05),
    velocity_range: tuple[float, float] = (0.0, 0.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset robot joints by scaling default joint positions and velocities."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if len(env_ids) == 0:
        return

    asset: Entity = env.scene[asset_cfg.name]
    pos_lo, pos_hi = position_range
    vel_lo, vel_hi = velocity_range
    default_pos = asset.data.default_joint_pos[env_ids]
    default_vel = asset.data.default_joint_vel[env_ids]
    pos_scale = pos_lo + (pos_hi - pos_lo) * torch.rand_like(default_pos)
    vel_scale = vel_lo + (vel_hi - vel_lo) * torch.rand_like(default_vel)
    joint_pos = default_pos * pos_scale
    joint_vel = default_vel * vel_scale
    soft_limits = asset.data.soft_joint_pos_limits[env_ids]
    joint_pos = torch.clamp(joint_pos, soft_limits[..., 0], soft_limits[..., 1])
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


def push_by_setting_velocity(
    env: ParkourManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Randomly perturb robot planar velocity."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if len(env_ids) == 0:
        return

    asset: Entity = env.scene[asset_cfg.name]
    vel_w = asset.data.root_link_vel_w[env_ids].clone()
    for axis_idx, axis_name in enumerate(("x", "y", "z")):
        if axis_name in velocity_range:
            lo, hi = velocity_range[axis_name]
            # Overwrite velocity component (matching original IsaacLab push_by_setting_velocity).
            vel_w[:, axis_idx] = lo + (hi - lo) * torch.rand(len(env_ids), device=env.device)
    asset.write_root_link_velocity_to_sim(vel_w, env_ids=env_ids)
