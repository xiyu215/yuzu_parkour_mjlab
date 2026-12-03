"""Configuration dataclasses for parkour procedural terrains in mjlab."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    TerrainOutput,
)


@dataclass
class ParkourSubTerrainBaseCfg(SubTerrainCfg):
    """Base configuration for parkour sub-terrains."""

    size: tuple[float, float] = (16.0, 4.0)
    horizontal_scale: float = 0.08
    vertical_scale: float = 0.005
    border_width: float = 0.0
    slope_threshold: float | None = 1.5
    platform_len: float = 2.5
    platform_height: float = 0.0
    edge_width_thresh: float = 0.05
    use_simplified: bool = False
    difficulty: float = 0.0
    seed: int | None = None
    terrain_func: Callable[..., Any] | None = None

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        raise NotImplementedError(
            "Parkour sub-terrains are invoked via ParkourTerrainGenerator._create_parkour_geom."
        )


@dataclass(kw_only=True)
class ParkourTerrainGeneratorCfg(TerrainGeneratorCfg):
    """Configuration for ParkourTerrainGenerator."""

    num_goals: int = 8
    horizontal_scale: float = 0.08
    vertical_scale: float = 0.005
    slope_threshold: float | None = 1.5
    random_difficulty: bool = False
    sub_terrains: dict[str, ParkourSubTerrainBaseCfg] = field(default_factory=dict)
