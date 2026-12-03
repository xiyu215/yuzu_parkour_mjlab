"""Parkour episode termination conditions ported to mjlab."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat, wrap_to_pi
from parkour_mjlab.envs.mdp.parkours import ParkourEvent

if TYPE_CHECKING:
    from parkour_mjlab.envs import ParkourManagerBasedRlEnv


def fallen(
    env: ParkourManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    roll, pitch, _ = euler_xyz_from_quat(asset.data.root_link_quat_w)
    roll_cutoff = torch.abs(wrap_to_pi(roll)) > 1.5
    pitch_cutoff = torch.abs(wrap_to_pi(pitch)) > 1.5
    height_cutoff = asset.data.root_link_pos_w[:, 2] < -0.25
    return roll_cutoff | pitch_cutoff | height_cutoff


def course_complete(env: ParkourManagerBasedRlEnv) -> torch.Tensor:
    parkour: ParkourEvent = env.parkour_manager.get_term("base_parkour")
    return parkour.cur_goal_idx >= parkour.num_goals
