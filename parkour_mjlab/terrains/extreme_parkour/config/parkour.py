"""Default Extreme Parkour terrain generator configuration for mjlab."""

from __future__ import annotations

from parkour_mjlab.terrains.extreme_parkour import (
    ExtremeParkourDemoTerrainCfg,
    ExtremeParkourGapTerrainCfg,
    ExtremeParkourHurdleTerrainCfg,
    ExtremeParkourStepTerrainCfg,
    ExtremeParkourTerrainCfg,
)
from parkour_mjlab.terrains.parkour_terrain_generator_cfg import ParkourTerrainGeneratorCfg


def make_extreme_parkour_terrains_cfg(
    num_rows: int = 10,
    num_cols: int = 20,
    horizontal_scale: float = 0.08,
    curriculum: bool = True,
    difficulty_range: tuple[float, float] = (0.0, 1.0),
    random_difficulty: bool = False,
) -> ParkourTerrainGeneratorCfg:
    """Factory returning a fresh ParkourTerrainGeneratorCfg."""
    return ParkourTerrainGeneratorCfg(
        size=(16.0, 4.0),
        border_width=20.0,
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=horizontal_scale,
        vertical_scale=0.005,
        slope_threshold=1.5,
        difficulty_range=difficulty_range,
        curriculum=curriculum,
        random_difficulty=random_difficulty,
        sub_terrains={
            "parkour_gap": ExtremeParkourGapTerrainCfg(
                proportion=0.2,
                apply_roughness=True,
                x_range=(0.8, 1.5),
                half_valid_width=(0.6, 1.2),
                gap_size="0.1 + 0.7*difficulty",
            ),
            "parkour_hurdle": ExtremeParkourHurdleTerrainCfg(
                proportion=0.2,
                apply_roughness=True,
                x_range=(1.2, 2.2),
                half_valid_width=(0.4, 0.8),
                hurdle_height_range="0.1+0.1*difficulty, 0.15+0.25*difficulty",
            ),
            "parkour_flat": ExtremeParkourHurdleTerrainCfg(
                proportion=0.2,
                apply_roughness=True,
                apply_flat=True,
                x_range=(1.2, 2.2),
                half_valid_width=(0.4, 0.8),
                hurdle_height_range="0.1+0.1*difficulty, 0.15+0.15*difficulty",
            ),
            "parkour_step": ExtremeParkourStepTerrainCfg(
                proportion=0.2,
                apply_roughness=True,
                x_range=(0.3, 1.5),
                half_valid_width=(0.5, 1.0),
                step_height="0.1 + 0.35*difficulty",
            ),
            "parkour": ExtremeParkourTerrainCfg(
                proportion=0.2,
                apply_roughness=True,
                x_range="-0.1, 0.1+0.3*difficulty",
                y_range="0.2, 0.3+0.1*difficulty",
                stone_len="0.9 - 0.3*difficulty, 1 - 0.2*difficulty",
                incline_height="0.25*difficulty",
                last_incline_height="incline_height + 0.1 - 0.1*difficulty",
            ),
            "parkour_demo": ExtremeParkourDemoTerrainCfg(
                proportion=0.0,
                apply_roughness=True,
            ),
        },
    )
