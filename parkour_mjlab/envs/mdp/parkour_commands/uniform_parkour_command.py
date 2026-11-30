"""UniformParkourCommand with per-env velocity/heading bands for LP-ACRL."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm
from mjlab.utils.lab_api import math as math_utils

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from .parkour_command_cfg import ParkourCommandCfg


class UniformParkourCommand(CommandTerm):
    """Samples per-env forward velocity and heading commands with LP-ACRL range hooks."""

    cfg: ParkourCommandCfg

    def __init__(self, cfg: ParkourCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_target = torch.zeros(self.num_envs, device=self.device)

        self.vel_x_lo = torch.full((self.num_envs,), float(cfg.ranges.lin_vel_x[0]), device=self.device)
        self.vel_x_hi = torch.full((self.num_envs,), float(cfg.ranges.lin_vel_x[1]), device=self.device)
        self.heading_lo = torch.full((self.num_envs,), float(cfg.ranges.heading[0]), device=self.device)
        self.heading_hi = torch.full((self.num_envs,), float(cfg.ranges.heading[1]), device=self.device)

        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

    def set_lin_vel_x_range(self, env_ids, lo, hi) -> None:
        self.vel_x_lo[env_ids] = torch.as_tensor(lo, device=self.device, dtype=self.vel_x_lo.dtype)
        self.vel_x_hi[env_ids] = torch.as_tensor(hi, device=self.device, dtype=self.vel_x_hi.dtype)

    def set_heading_range(self, env_ids, lo, hi) -> None:
        self.heading_lo[env_ids] = torch.as_tensor(lo, device=self.device, dtype=self.heading_lo.dtype)
        self.heading_hi[env_ids] = torch.as_tensor(hi, device=self.device, dtype=self.heading_hi.dtype)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def _update_metrics(self) -> None:
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max(max_command_time / self._env.step_dt, 1.0)
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2], dim=-1)
            / max_command_step
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2])
            / max_command_step
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        lo = self.vel_x_lo[env_ids]
        hi = self.vel_x_hi[env_ids]
        self.vel_command_b[env_ids, 0] = lo + (hi - lo) * torch.rand(len(env_ids), device=self.device)
        h_lo = self.heading_lo[env_ids]
        h_hi = self.heading_hi[env_ids]
        self.heading_target[env_ids] = h_lo + (h_hi - h_lo) * torch.rand(len(env_ids), device=self.device)
        if self.cfg.small_commands_to_zero:
            self.vel_command_b[env_ids, :2] *= (
                torch.abs(self.vel_command_b[env_ids, 0:1]) > self.cfg.clips.lin_vel_clip
            )

    def _update_command(self) -> None:
        heading_error = (
            math_utils.wrap_to_pi(self.heading_target - self.robot.data.heading_w)
            * self.cfg.heading_control_stiffness
        )
        self.vel_command_b[:, 2] = torch.clip(heading_error, min=-1.0, max=1.0)
        self.vel_command_b[:, 2] *= torch.abs(self.vel_command_b[:, 2]) > self.cfg.clips.ang_vel_clip
