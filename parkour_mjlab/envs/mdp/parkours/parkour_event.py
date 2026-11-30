"""ParkourEvent: tracks per-env parkour waypoints, target yaw, and terrain assignments in mjlab."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from parkour_mjlab.managers import ParkourTerm
from parkour_mjlab.terrains import (
    ParkourTerrainEntity,
    ParkourTerrainGenerator,
    ParkourTerrainGeneratorCfg,
)

if TYPE_CHECKING:
    from parkour_mjlab.envs import ParkourManagerBasedRlEnv
    from .parkour_events_cfg import ParkourEventsCfg


class ParkourEvent(ParkourTerm):
    """Tracks current/next parkour goals and refreshes env_origins on reset."""

    cfg: ParkourEventsCfg

    def __init__(self, cfg: ParkourEventsCfg, env: ParkourManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.episode_length_s = env.cfg.episode_length_s
        self.reach_goal_delay = cfg.reach_goal_delay
        self.num_future_goal_obs = cfg.num_future_goal_obs
        self.next_goal_threshold = cfg.next_goal_threshold
        self.simulation_time = env.step_dt
        self.env = env
        self.debug_vis = cfg.debug_vis

        self.robot: Entity = env.scene[cfg.entity_name]
        self.metrics["far_from_current_goal"] = torch.zeros(self.num_envs, device="cpu")
        self.metrics["how_far_from_start_point"] = torch.zeros(self.num_envs, device="cpu")
        self.metrics["terrain_levels"] = torch.zeros(self.num_envs, device="cpu")
        self.metrics["current_goal_idx"] = torch.zeros(self.num_envs, device="cpu")

        self.dis_to_start_pos = torch.zeros(self.num_envs, device=self.device)
        terrain = self.env.scene.terrain
        assert isinstance(terrain, ParkourTerrainEntity)
        assert terrain.terrain_generator_class is not None
        assert terrain.cfg.terrain_generator is not None
        assert terrain.env_origins is not None
        assert terrain.terrain_origins is not None

        self.terrain: ParkourTerrainEntity = terrain
        terrain_generator: ParkourTerrainGenerator = terrain.terrain_generator_class
        parkour_terrain_cfg: ParkourTerrainGeneratorCfg = terrain.cfg.terrain_generator

        self.num_goals = parkour_terrain_cfg.num_goals
        self.env_class = torch.zeros(self.num_envs, device=self.device)
        self.env_origins = self.terrain.env_origins
        self.terrain_type = terrain_generator.terrain_type
        self.terrain_class = torch.from_numpy(self.terrain_type).to(self.device).to(torch.float32)
        self.env_class[:] = self.terrain_class[self.terrain.terrain_levels, self.terrain.terrain_types]

        self.terrain_goals = torch.from_numpy(terrain_generator.goals).to(self.device).to(torch.float32)
        self.env_goals = torch.zeros(
            self.num_envs,
            self.terrain_goals.shape[2] + self.num_future_goal_obs,
            3,
            device=self.device,
        )
        self.cur_goal_idx = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.goal_advanced = torch.zeros_like(self.cur_goal_idx, dtype=torch.bool)
        temp = self.terrain_goals[self.terrain.terrain_levels, self.terrain.terrain_types]
        last_col = temp[:, -1].unsqueeze(1)
        self.env_goals[:] = torch.cat((temp, last_col.repeat(1, self.num_future_goal_obs, 1)), dim=1)
        self.cur_goals = self._gather_cur_goals()
        self.next_goals = self._gather_cur_goals(future=1)
        self.reach_goal_timer = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self.total_terrain_names = terrain_generator.terrain_names
        np_levels = self.terrain.terrain_levels.detach().cpu().numpy()
        np_types = self.terrain.terrain_types.detach().cpu().numpy()
        self.env_per_terrain_name = self.total_terrain_names[np_levels, np_types]
        self._reset_offset = float(cfg.reset_offset)

        robot_root_pos_w = self.robot.data.root_link_pos_w[:, :2] - self.env_origins[:, :2]
        self._update_target_vectors(robot_root_pos_w)

    def _update_target_vectors(self, robot_root_pos_w: torch.Tensor) -> None:
        self.target_pos_rel = self.cur_goals[:, :2] - robot_root_pos_w
        self.next_target_pos_rel = self.next_goals[:, :2] - robot_root_pos_w
        norm = torch.norm(self.target_pos_rel, dim=-1, keepdim=True)
        target_vec_norm = self.target_pos_rel / (norm + 1e-5)
        self.target_yaw = torch.atan2(target_vec_norm[:, 1], target_vec_norm[:, 0])
        norm = torch.norm(self.next_target_pos_rel, dim=-1, keepdim=True)
        target_vec_norm = self.next_target_pos_rel / (norm + 1e-5)
        self.next_target_yaw = torch.atan2(target_vec_norm[:, 1], target_vec_norm[:, 0])

    def __call__(self) -> None:
        self.cur_goals = self._gather_cur_goals()
        self.next_goals = self._gather_cur_goals(future=1)

    def _gather_cur_goals(self, future: int = 0) -> torch.Tensor:
        max_idx = self.env_goals.shape[1] - 1
        idx = torch.clamp(self.cur_goal_idx + future, max=max_idx)
        return self.env_goals.gather(1, idx[:, None, None].expand(-1, -1, self.env_goals.shape[-1])).squeeze(1)

    def _update_command(self) -> None:
        next_flag = self.reach_goal_timer > (self.reach_goal_delay / self.simulation_time)
        self.goal_advanced = next_flag
        self.cur_goal_idx[next_flag] += 1
        self.reach_goal_timer[next_flag] = 0

        robot_root_pos_w = self.robot.data.root_link_pos_w[:, :2] - self.env_origins[:, :2]
        self.reached_goal_ids = torch.norm(robot_root_pos_w - self.cur_goals[:, :2], dim=1) < self.next_goal_threshold
        reached_idx = self.reached_goal_ids.nonzero(as_tuple=False).squeeze(-1)
        if reached_idx.numel() > 0:
            self.reach_goal_timer[reached_idx] += 1

        self.cur_goals = self._gather_cur_goals()
        self.next_goals = self._gather_cur_goals(future=1)
        self._update_target_vectors(robot_root_pos_w)

        assert self.terrain.cfg.terrain_generator is not None
        start_pos = self.env_origins[:, :2] - torch.tensor(
            (self.terrain.cfg.terrain_generator.size[1] + self._reset_offset, 0.0),
            device=self.device,
        )
        self.dis_to_start_pos = torch.norm(start_pos - self.robot.data.root_link_pos_w[:, :2], dim=1)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        assert self.terrain.cfg.terrain_generator is not None
        assert self.terrain.terrain_origins is not None

        start_pos = self.env_origins[env_ids, :2] - torch.tensor(
            (self.terrain.cfg.terrain_generator.size[1] + self._reset_offset, 0.0),
            device=self.device,
        )
        self.dis_to_start_pos[env_ids] = torch.norm(
            start_pos - self.robot.data.root_link_pos_w[env_ids, :2], dim=1
        )

        if self.cfg.enable_distance_level_curriculum:
            threshold = self.env.command_manager.get_command("base_velocity")[env_ids, 0] * self.episode_length_s
            completed = self.cur_goal_idx[env_ids] >= self.num_goals
            move_up = completed | (self.dis_to_start_pos[env_ids] > 0.8 * threshold)
            move_down = (~completed) & (self.dis_to_start_pos[env_ids] < 0.4 * threshold) & (
                self.cur_goal_idx[env_ids] < (self.num_goals // 2)
            )
            self.terrain.terrain_levels[env_ids] += 1 * move_up.long() - 1 * move_down.long()
            max_lv = self.terrain.max_terrain_level
            hard_lo = max(max_lv - 3, 0)
            rand_all = torch.randint_like(self.terrain.terrain_levels[env_ids], max_lv)
            rand_hard = torch.randint(
                hard_lo, max_lv, self.terrain.terrain_levels[env_ids].shape,
                device=self.device, dtype=self.terrain.terrain_levels.dtype,
            )
            keep_hard = torch.rand(len(env_ids), device=self.device) < 0.5
            wrap_level = torch.where(keep_hard, rand_hard, rand_all)
            self.terrain.terrain_levels[env_ids] = torch.where(
                self.terrain.terrain_levels[env_ids] >= max_lv,
                wrap_level,
                torch.clip(self.terrain.terrain_levels[env_ids], 0),
            )

        self.env_origins[env_ids] = self.terrain.terrain_origins[
            self.terrain.terrain_levels[env_ids], self.terrain.terrain_types[env_ids]
        ]
        self.env_class[env_ids] = self.terrain_class[
            self.terrain.terrain_levels[env_ids], self.terrain.terrain_types[env_ids]
        ]

        temp = self.terrain_goals[self.terrain.terrain_levels, self.terrain.terrain_types]
        last_col = temp[:, -1].unsqueeze(1)
        self.env_goals[:] = torch.cat((temp, last_col.repeat(1, self.cfg.num_future_goal_obs, 1)), dim=1)

        self.reach_goal_timer[env_ids] = 0
        self.cur_goal_idx[env_ids] = 0
        self.goal_advanced[env_ids] = False
        self.cur_goals = self._gather_cur_goals()
        self.next_goals = self._gather_cur_goals(future=1)

        robot_root_pos_w = self.robot.data.root_link_pos_w[:, :2] - self.env_origins[:, :2]
        self._update_target_vectors(robot_root_pos_w)

        np_levels = self.terrain.terrain_levels.detach().cpu().numpy()
        np_types = self.terrain.terrain_types.detach().cpu().numpy()
        self.env_per_terrain_name = self.total_terrain_names[np_levels, np_types]

    def _update_metrics(self) -> None:
        self.metrics["terrain_levels"] = self.terrain.terrain_levels.float().detach().cpu()
        robot_root_pos_w = self.robot.data.root_link_pos_w[:, :2] - self.env_origins[:, :2]
        self.metrics["far_from_current_goal"] = (
            torch.norm(self.cur_goals[:, :2] - robot_root_pos_w, dim=-1) - self.next_goal_threshold
        ).detach().cpu()
        self.metrics["current_goal_idx"] = self.cur_goal_idx.float().detach().cpu()
        self.metrics["how_far_from_start_point"] = self.dis_to_start_pos.detach().cpu()
