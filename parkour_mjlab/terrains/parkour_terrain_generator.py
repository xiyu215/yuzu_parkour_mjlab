"""Parkour terrain generator extending mjlab TerrainGenerator with goals and edge masks."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
    TerrainGenerator,
    TerrainGeometry,
    TerrainOutput,
)

from .parkour_terrain_generator_cfg import (
    ParkourSubTerrainBaseCfg,
    ParkourTerrainGeneratorCfg,
)


@dataclass
class ParkourTerrainOutput(TerrainOutput):
    goals: np.ndarray | None = None
    goal_heights: np.ndarray | None = None
    x_edge_mask: np.ndarray | None = None


class ParkourTerrainGenerator(TerrainGenerator):
    """Generates a (num_rows x num_cols) parkour terrain grid in MuJoCo MjSpec.

    Unlike mjlab's base TerrainGenerator (which forces num_cols = len(sub_terrains)
    in curriculum mode), this preserves arbitrary ``num_cols`` distributed by
    ``proportion`` so LP-ACRL and ParkourEvent see the exact same column layout as
    IsaacLab_Parkour.
    """

    cfg: ParkourTerrainGeneratorCfg

    def __init__(self, cfg: ParkourTerrainGeneratorCfg, device: str = "cpu") -> None:
        if len(cfg.sub_terrains) == 0:
            raise ValueError("At least one sub_terrain must be specified.")
        self.cfg = cfg
        self.device = device
        self._num_cols = cfg.num_cols
        self.num_goals = cfg.num_goals

        # Propagate shared grid settings into each sub-terrain config.
        for sub_cfg in self.cfg.sub_terrains.values():
            sub_cfg.size = self.cfg.size
            sub_cfg.horizontal_scale = self.cfg.horizontal_scale
            sub_cfg.vertical_scale = self.cfg.vertical_scale
            sub_cfg.slope_threshold = self.cfg.slope_threshold

        seed = self.cfg.seed if self.cfg.seed is not None else int(np.random.randint(0, 10000))
        self.np_rng = np.random.default_rng(seed)
        np.random.seed(seed)

        self.terrain_origins = np.zeros((self.cfg.num_rows, self._num_cols, 3), dtype=np.float64)
        self.terrain_type = np.zeros((self.cfg.num_rows, self._num_cols), dtype=np.int32)
        self.goals = np.zeros((self.cfg.num_rows, self._num_cols, self.num_goals, 3), dtype=np.float64)
        self.terrain_names = np.empty((self.cfg.num_rows, self._num_cols, 1), dtype=object)
        self.goal_heights = np.zeros((self.cfg.num_rows, self._num_cols, self.num_goals), dtype=np.float32)

        width_pixels = int(cfg.size[0] / cfg.horizontal_scale) + 1
        length_pixels = int(cfg.size[1] / cfg.horizontal_scale) + 1
        self.total_width_pixels = width_pixels * cfg.num_rows
        self.total_length_pixels = length_pixels * self._num_cols
        self.x_edge_maskes = np.zeros(
            (cfg.num_rows, self._num_cols, width_pixels, length_pixels), dtype=np.bool_
        )

        self.flat_patches: dict[str, np.ndarray] = {}
        self.flat_patch_radii: dict[str, float] = {}

    def _generate_random_terrains(self, spec: mujoco.MjSpec) -> None:
        proportions = np.array([s.proportion for s in self.cfg.sub_terrains.values()], dtype=np.float64)
        proportions /= np.sum(proportions)
        sub_cfgs = list(self.cfg.sub_terrains.values())
        sub_names = list(self.cfg.sub_terrains.keys())

        for index in range(self.cfg.num_rows * self._num_cols):
            sub_row, sub_col = np.unravel_index(index, (self.cfg.num_rows, self._num_cols))
            sub_row, sub_col = int(sub_row), int(sub_col)
            sub_index = int(self.np_rng.choice(len(proportions), p=proportions))
            difficulty = float(self.np_rng.uniform(*self.cfg.difficulty_range))
            self._place_sub_terrain(
                spec, sub_row, sub_col, sub_index, sub_names[sub_index], sub_cfgs[sub_index], difficulty
            )

    def _generate_curriculum_terrains(self, spec: mujoco.MjSpec) -> None:
        proportions = np.array([s.proportion for s in self.cfg.sub_terrains.values()], dtype=np.float64)
        proportions /= np.sum(proportions)
        cumsum = np.cumsum(proportions)

        sub_indices = []
        for col in range(self._num_cols):
            idx = int(np.min(np.where(col / self._num_cols + 1e-3 < cumsum)[0]))
            sub_indices.append(idx)

        sub_cfgs = list(self.cfg.sub_terrains.values())
        sub_names = list(self.cfg.sub_terrains.keys())
        lower, upper = self.cfg.difficulty_range

        for sub_col in range(self._num_cols):
            sub_index = sub_indices[sub_col]
            for sub_row in range(self.cfg.num_rows):
                if self.cfg.random_difficulty:
                    t = (sub_row + float(self.np_rng.uniform())) / self.cfg.num_rows
                else:
                    t = sub_row / max(self.cfg.num_rows - 1, 1)
                difficulty = lower + (upper - lower) * t
                self._place_sub_terrain(
                    spec, sub_row, sub_col, sub_index, sub_names[sub_index], sub_cfgs[sub_index], difficulty
                )

    def _place_sub_terrain(
        self,
        spec: mujoco.MjSpec,
        sub_row: int,
        sub_col: int,
        sub_index: int,
        sub_name: str,
        sub_cfg: ParkourSubTerrainBaseCfg,
        difficulty: float,
    ) -> None:
        cfg_copy = copy.deepcopy(sub_cfg)
        cfg_copy.difficulty = float(difficulty)
        cfg_copy.seed = self.cfg.seed

        assert cfg_copy.terrain_func is not None, f"Sub-terrain '{sub_name}' missing terrain_func"
        geometries, local_origin, goals, goal_heights, x_edge_mask = cfg_copy.terrain_func(
            difficulty, cfg_copy, self.num_goals, spec, self.np_rng
        )

        world_pos = self._get_sub_terrain_position(sub_row, sub_col)
        for t_geom in geometries:
            assert isinstance(t_geom, TerrainGeometry)
            if t_geom.geom is not None:
                t_geom.geom.pos = np.array(t_geom.geom.pos) + world_pos

        self.terrain_origins[sub_row, sub_col] = local_origin + world_pos
        self.terrain_type[sub_row, sub_col] = sub_index
        self.terrain_names[sub_row, sub_col, 0] = sub_name
        self.goals[sub_row, sub_col, :, :2] = goals
        self.goal_heights[sub_row, sub_col, :] = goal_heights
        self.x_edge_maskes[sub_row, sub_col, :, :] = x_edge_mask
