"""LP-ACRL Automatic Curriculum ported to mjlab."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.manager_base import ManagerTermBase

if TYPE_CHECKING:
    from parkour_mjlab.envs import ParkourManagerBasedRlEnv


def _as_bucket_list(value) -> list[tuple[float, float]]:
    return [(float(lo), float(hi)) for lo, hi in value]


class LPAutomaticCurriculum(ManagerTermBase):
    """Learning-progress driven automatic curriculum over (terrain_type, level, lin_vel, heading)."""

    cfg: LPAutomaticCurriculumCfg

    def __init__(self, cfg: LPAutomaticCurriculumCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)

        self._lin_vel_buckets = _as_bucket_list(cfg.lin_vel_buckets)
        self._heading_buckets = None if cfg.heading_buckets is None else _as_bucket_list(cfg.heading_buckets)
        self._beta = max(float(cfg.temperature), 1e-8)
        self._uniform_mix = float(cfg.uniform_mix)
        self._min_prob = float(cfg.min_prob)
        self._optimism_margin = float(cfg.optimism_margin)
        self._optimistic = bool(cfg.optimistic_init)
        self._min_samples = max(int(cfg.min_samples), 1)
        self._stage_length = max(int(cfg.stage_length_steps), 1)
        self._log_per_type_level = bool(cfg.log_per_type_level)

        terrain = env.scene.terrain
        if terrain is None or not hasattr(terrain, "terrain_generator_class") or terrain.terrain_generator_class is None:
            raise RuntimeError(
                "[LP-ACRL] env.scene.terrain is not a ParkourTerrainEntity (no 'terrain_generator_class')."
            )
        gen = terrain.terrain_generator_class

        names = np.asarray(gen.terrain_names[0, :, 0]).astype(str)
        available = [str(n) for n in np.unique(names)]
        if cfg.terrain_type_names is None:
            self._type_names = available
        else:
            self._type_names = [str(n) for n in cfg.terrain_type_names]
            missing = [n for n in self._type_names if n not in available]
            if missing:
                raise ValueError(f"[LP-ACRL] terrain types {missing} not found; available: {available}")

        cols_per_type = [np.nonzero(names == n)[0] for n in self._type_names]
        self._num_types = len(cols_per_type)
        max_cols = max(len(c) for c in cols_per_type)
        col_table = np.zeros((self._num_types, max_cols), dtype=np.int64)
        col_count = np.zeros((self._num_types,), dtype=np.int64)
        for t, cols in enumerate(cols_per_type):
            col_table[t, : len(cols)] = cols
            col_table[t, len(cols) :] = cols[0]
            col_count[t] = len(cols)
        self._col_table = torch.as_tensor(col_table, device=self.device, dtype=torch.long)
        self._col_count = torch.as_tensor(col_count, device=self.device, dtype=torch.long)

        if terrain.terrain_origins is None:
            raise RuntimeError("[LP-ACRL] terrain has no 'terrain_origins'.")
        num_rows = int(terrain.terrain_origins.shape[0])
        if cfg.terrain_levels is None:
            self._level_values = list(range(num_rows))
        else:
            self._level_values = [int(lv) for lv in cfg.terrain_levels]
        self._level_table = torch.as_tensor(self._level_values, device=self.device, dtype=torch.long)
        self._num_levels = len(self._level_values)

        self._num_lin = len(self._lin_vel_buckets)
        self._num_heading = 1 if self._heading_buckets is None else len(self._heading_buckets)
        self._lin_lo = torch.as_tensor([b[0] for b in self._lin_vel_buckets], device=self.device)
        self._lin_hi = torch.as_tensor([b[1] for b in self._lin_vel_buckets], device=self.device)
        self._head_lo = self._head_hi = None
        if self._heading_buckets is not None:
            self._head_lo = torch.as_tensor([b[0] for b in self._heading_buckets], device=self.device)
            self._head_hi = torch.as_tensor([b[1] for b in self._heading_buckets], device=self.device)

        self._num_tasks = self._num_types * self._num_levels * self._num_lin * self._num_heading
        self._prob = torch.full((self._num_tasks,), 1.0 / self._num_tasks, device=self.device)
        self._task_id = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._sum = torch.zeros(self._num_tasks, device=self.device)
        self._count = torch.zeros(self._num_tasks, device=self.device)
        self._mean = torch.zeros(self._num_tasks, device=self.device)
        self._prev_mean = torch.zeros(self._num_tasks, device=self.device)
        self._last_seen_stage = torch.full((self._num_tasks,), -1, device=self.device, dtype=torch.long)
        self._lp = torch.zeros(self._num_tasks, device=self.device)
        self._ever_sampled = torch.zeros(self._num_tasks, device=self.device, dtype=torch.bool)
        self._stage = 0
        self._next_stage_step = self._stage_length
        self._log_pending = False
        self._batch_vel_mid = torch.zeros(1, device=self.device)
        self._batch_level = torch.zeros(1, device=self.device)

        self._command_term = env.command_manager.get_term(cfg.command_name)
        self._has_vel_hook = hasattr(self._command_term, "set_lin_vel_x_range")
        self._has_heading_hook = hasattr(self._command_term, "set_heading_range")

        print(
            f"[LP-ACRL] {self._num_types} terrain types x {self._num_levels} levels x "
            f"{self._num_lin} lin-vel buckets x {self._num_heading} heading buckets "
            f"= {self._num_tasks} task instances"
        )

        if cfg.auto_disable_distance_curriculum:
            parkour_term = env.parkour_manager.get_term(cfg.parkour_term_name)
            if getattr(parkour_term.cfg, "enable_distance_level_curriculum", False):
                parkour_term.cfg.enable_distance_level_curriculum = False
                print("[LP-ACRL] Disabled distance-based level curriculum in ParkourEvent.")

    def __call__(self, env: ParkourManagerBasedRlEnv, env_ids: torch.Tensor | slice) -> dict | None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        elif not torch.is_tensor(env_ids):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        else:
            env_ids = env_ids.to(self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return None

        self._record_episodes(env, env_ids)
        if env.common_step_counter >= self._next_stage_step:
            self._advance_stage()
            self._next_stage_step = self._stage * self._stage_length + self._stage_length

        self._assign_tasks(env, env_ids)
        if self._log_pending:
            self._log_pending = False
            return self._build_log()
        return None

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        del env_ids
        self._log_pending = False

    def _record_episodes(self, env: ParkourManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
        finished = env.episode_length_buf[env_ids] > 0
        if not torch.any(finished):
            return
        done_ids = env_ids[finished]
        ep_sums = env.reward_manager._episode_sums
        if not ep_sums:
            return
        total_return = torch.stack(list(ep_sums.values())).sum(dim=0)[done_ids]
        tids = self._task_id[done_ids]
        self._sum.scatter_add_(0, tids, total_return)
        self._count.scatter_add_(0, tids, torch.ones_like(total_return))

    def _advance_stage(self) -> None:
        sufficient = self._count >= self._min_samples
        has_prev = self._last_seen_stage == (self._stage - 1)
        valid_lp = sufficient & has_prev

        cur_mean = torch.where(sufficient, self._sum / torch.clamp(self._count, min=1.0), self._mean)
        lp = torch.zeros_like(self._lp)
        lp[valid_lp] = cur_mean[valid_lp] - self._mean[valid_lp]

        if torch.any(valid_lp):
            max_lp = lp[valid_lp].max()
            if self._optimistic:
                scores = torch.where(valid_lp, lp, max_lp + self._optimism_margin)
                probs = torch.softmax(scores / self._beta, dim=0)
            else:
                probs = self._prob.clone()
                probs[valid_lp] = torch.softmax(lp[valid_lp] / self._beta, dim=0) * probs[valid_lp].sum()
        else:
            probs = torch.full((self._num_tasks,), 1.0 / self._num_tasks, device=self.device)

        uniform = torch.full((self._num_tasks,), 1.0 / self._num_tasks, device=self.device)
        probs = (1.0 - self._uniform_mix) * probs + self._uniform_mix * uniform
        probs = torch.clamp(probs, min=self._min_prob)
        probs = probs / probs.sum()

        self._prev_mean = self._mean.clone()
        self._mean = cur_mean
        self._lp = lp
        self._prob = probs
        self._ever_sampled |= sufficient
        self._last_seen_stage = torch.where(
            sufficient, torch.full_like(self._last_seen_stage, self._stage), self._last_seen_stage
        )
        self._sum.zero_()
        self._count.zero_()
        self._stage += 1
        self._log_pending = True

    def _assign_tasks(self, env: ParkourManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        sampled = torch.multinomial(self._prob, num_samples=n, replacement=True)
        self._task_id[env_ids] = sampled

        heading_idx = sampled % self._num_heading
        rem = sampled // self._num_heading
        vel_idx = rem % self._num_lin
        rem = rem // self._num_lin
        level_idx = rem % self._num_levels
        type_idx = rem // self._num_levels

        # Map terrain type -> random column belonging to that type.
        col_counts = self._col_count[type_idx]
        rand_col_offset = (torch.rand(n, device=self.device) * col_counts.float()).long()
        cols = self._col_table[type_idx, rand_col_offset]
        levels = self._level_table[level_idx]

        terrain = env.scene.terrain
        assert terrain is not None
        terrain.terrain_types[env_ids] = cols
        terrain.terrain_levels[env_ids] = levels

        if self._has_vel_hook:
            self._command_term.set_lin_vel_x_range(env_ids, self._lin_lo[vel_idx], self._lin_hi[vel_idx])
        if self._has_heading_hook and self._head_lo is not None and self._head_hi is not None:
            self._command_term.set_heading_range(env_ids, self._head_lo[heading_idx], self._head_hi[heading_idx])

        self._batch_vel_mid = 0.5 * (self._lin_lo[vel_idx] + self._lin_hi[vel_idx]).mean().view(1)
        self._batch_level = levels.float().mean().view(1)

    def _build_log(self) -> dict[str, float]:
        out: dict[str, float] = {
            "mean_lp": float(self._lp.mean().item()),
            "max_prob": float(self._prob.max().item()),
            "mean_lin_vel_cmd": float(self._batch_vel_mid.item()),
            "mean_terrain_level": float(self._batch_level.item()),
        }
        if self._log_per_type_level:
            out["stage"] = float(self._stage)
            out["num_tasks"] = float(self._num_tasks)
            out["visited_ratio"] = float(self._ever_sampled.float().mean().item())
            p = torch.clamp(self._prob, min=1e-12)
            out["entropy"] = float((-(p * torch.log(p)).sum()).item())
        return out


@dataclass(kw_only=True)
class LPAutomaticCurriculumCfg(CurriculumTermCfg):
    """Configuration for LPAutomaticCurriculum."""

    func: Any = LPAutomaticCurriculum
    lin_vel_buckets: Sequence[tuple[float, float]] = field(
        default_factory=lambda: [(0.3, 0.5), (0.5, 0.7), (0.7, 1.0), (1.0, 1.2)]
    )
    heading_buckets: Sequence[tuple[float, float]] | None = None
    terrain_type_names: Sequence[str] | None = None
    terrain_levels: Sequence[int] | None = None
    temperature: float = 5.0
    uniform_mix: float = 0.1
    min_prob: float = 1e-4
    optimism_margin: float = 0.05
    optimistic_init: bool = True
    min_samples: int = 32
    stage_length_steps: int = 2400
    command_name: str = "base_velocity"
    parkour_term_name: str = "base_parkour"
    auto_disable_distance_curriculum: bool = True
    log_per_type_level: bool = True
