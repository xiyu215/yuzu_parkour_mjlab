"""Heightfield-to-MuJoCo hfield conversion and edge-mask extraction for parkour terrains."""

from __future__ import annotations

import copy
import functools
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from scipy.ndimage import binary_dilation

from mjlab.terrains.heightfield_terrains import color_by_height
from mjlab.terrains.terrain_generator import TerrainGeometry

if TYPE_CHECKING:
    from .parkour_terrain_generator_cfg import ParkourSubTerrainBaseCfg

_MIN_HFIELD_HEIGHT = 1e-3


def compute_x_edge_mask(
    height_field: np.ndarray,
    horizontal_scale: float,
    vertical_scale: float,
    slope_threshold: float | None = None,
) -> np.ndarray:
    """Compute boolean mask of steep x-edges (identical to original convert_height_field_to_mesh)."""
    num_rows, num_cols = height_field.shape
    hf = height_field.astype(np.float32, copy=False)
    move_x = np.zeros((num_rows, num_cols), dtype=np.float32)
    if slope_threshold is not None:
        thresh = slope_threshold * (horizontal_scale / vertical_scale)
        move_x[: num_rows - 1, :] += (hf[1:num_rows, :] - hf[: num_rows - 1, :]) > thresh
        move_x[1:num_rows, :] -= (hf[: num_rows - 1, :] - hf[1:num_rows, :]) > thresh
    return move_x != 0


def parkour_field_to_hfield(func: Callable) -> Callable:
    """Decorator converting (height_field_raw, goals, goal_heights) into a MuJoCo hfield + parkour metadata."""

    @functools.wraps(func)
    def wrapper(
        difficulty: float,
        cfg: ParkourSubTerrainBaseCfg,
        num_goals: int,
        spec: mujoco.MjSpec,
        rng: np.random.Generator,
    ):
        del rng  # original terrain generators use np.random; seeded by generator
        if cfg.border_width > 0 and cfg.border_width < cfg.horizontal_scale:
            raise ValueError(
                f"The border width ({cfg.border_width}) must be >= horizontal_scale ({cfg.horizontal_scale})."
            )
        width_pixels = int(cfg.size[0] / cfg.horizontal_scale) + 1
        length_pixels = int(cfg.size[1] / cfg.horizontal_scale) + 1
        border_pixels = int(cfg.border_width / cfg.horizontal_scale)

        heights = np.zeros((width_pixels, length_pixels), dtype=np.int16)
        sub_terrain_size = (
            (width_pixels - 2 * border_pixels) * cfg.horizontal_scale,
            (length_pixels - 2 * border_pixels) * cfg.horizontal_scale,
        )
        terrain_size = copy.deepcopy(cfg.size)
        cfg.size = sub_terrain_size

        z_gen, goals, goal_heights = func(difficulty, cfg, num_goals)
        # Generators express goals in grid units scaled by horizontal_scale.
        # MjSpec places the first and last vertices on the physical tile boundaries.
        grid_spacing = np.asarray(terrain_size) / (np.asarray(heights.shape) - 1)
        goals = (goals / cfg.horizontal_scale + border_pixels) * grid_spacing - 0.5 * np.asarray(terrain_size)

        # Place z_gen inside border (handle border_pixels == 0 and +/-1 rounding cleanly).
        inner_h = width_pixels - 2 * border_pixels
        inner_w = length_pixels - 2 * border_pixels
        z_gen = z_gen[:inner_h, :inner_w]
        heights[
            border_pixels : border_pixels + z_gen.shape[0],
            border_pixels : border_pixels + z_gen.shape[1],
        ] = z_gen

        x_edge_mask = compute_x_edge_mask(
            heights, cfg.horizontal_scale, cfg.vertical_scale, cfg.slope_threshold
        )
        half_edge_width = int(cfg.edge_width_thresh / cfg.horizontal_scale)
        structure = np.ones((half_edge_width * 2 + 1, 1))
        x_edge_mask = binary_dilation(x_edge_mask, structure=structure)
        cfg.size = terrain_size

        # Convert discrete int16 heightfield to physical meters and compile to MuJoCo hfield.
        physical_z = heights.astype(np.float32) * float(cfg.vertical_scale)
        z_min = float(physical_z.min())
        z_max = float(physical_z.max())
        elevation_range = max(z_max - z_min, _MIN_HFIELD_HEIGHT)
        base_thickness = max(0.5, _MIN_HFIELD_HEIGHT)

        # MuJoCo hfields lay rows along Y and columns along X -> transpose (nx, ny) -> (ny, nx).
        norm_elev = ((physical_z - z_min) / elevation_range).astype(np.float32)
        norm_elev_t = np.ascontiguousarray(norm_elev.T)
        phys_t = np.ascontiguousarray(physical_z.T)

        unique_id = uuid.uuid4().hex
        hfield = spec.add_hfield(
            name=f"parkour_hf_{unique_id}",
            size=[
                cfg.size[0] / 2.0,
                cfg.size[1] / 2.0,
                elevation_range,
                base_thickness,
            ],
            nrow=norm_elev_t.shape[0],
            ncol=norm_elev_t.shape[1],
            userdata=norm_elev_t.flatten().tolist(),
        )
        # Pre-flip Y so mjlab color_by_height()'s internal np.flipud aligns with Viser hfield UVs.
        material_name = color_by_height(spec, norm_elev_t, unique_id, np.ascontiguousarray(np.flipud(phys_t)))
        body = spec.body("terrain")
        hfield_geom = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=hfield.name,
            pos=[cfg.size[0] / 2.0, cfg.size[1] / 2.0, z_min],
            material=material_name,
            friction=[1.0, 0.005, 0.0001],
        )

        # Compute spawn origin (local frame of sub-terrain, corner at (0,0)).
        x1 = max(int((cfg.size[0] * 0.5 - 1.0) / cfg.horizontal_scale), 0)
        x2 = min(int((cfg.size[0] * 0.5 + 1.0) / cfg.horizontal_scale), width_pixels)
        y1 = max(int((cfg.size[1] * 0.5 - 1.0) / cfg.horizontal_scale), 0)
        y2 = min(int((cfg.size[1] * 0.5 + 1.0) / cfg.horizontal_scale), length_pixels)
        origin_z = float(np.max(heights[x1:x2, y1:y2]) * cfg.vertical_scale)
        origin = np.array([0.5 * cfg.size[0], 0.5 * cfg.size[1], origin_z], dtype=np.float64)

        geom = TerrainGeometry(geom=hfield_geom, hfield=hfield)
        return [geom], origin, goals, goal_heights, x_edge_mask

    return wrapper
