"""ParkourTerrainEntity extending mjlab TerrainEntity to expose generator metadata."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab.terrains.terrain_entity import TerrainEntity, TerrainEntityCfg

from .parkour_terrain_generator import ParkourTerrainGenerator
from .parkour_terrain_generator_cfg import ParkourTerrainGeneratorCfg


@dataclass
class ParkourTerrainEntityCfg(TerrainEntityCfg):
    """TerrainEntityCfg that builds a ParkourTerrainEntity."""

    terrain_type: str = "generator"  # type: ignore[assignment]
    terrain_generator: ParkourTerrainGeneratorCfg | None = None

    def build_entity(self, device: str) -> ParkourTerrainEntity:
        return ParkourTerrainEntity(self, device=device)


class ParkourTerrainEntity(TerrainEntity):
    """TerrainEntity that uses ParkourTerrainGenerator and stores it as ``terrain_generator_class``."""

    cfg: ParkourTerrainEntityCfg
    terrain_generator_class: ParkourTerrainGenerator | None = None

    def _build_spec(self) -> None:
        self._spec = mujoco.MjSpec()

        if self.cfg.terrain_type == "generator":
            if self.cfg.terrain_generator is None:
                raise ValueError("terrain_generator must be specified for terrain_type 'generator'")
            terrain_generator = ParkourTerrainGenerator(
                self.cfg.terrain_generator, device=self._device
            )
            terrain_generator.compile(self._spec)
            self.terrain_generator_class = terrain_generator
            gen_cfg = self.cfg.terrain_generator
            # Distribute environments evenly across generated columns (which already reflect proportions).
            num_cols = terrain_generator.terrain_origins.shape[1]
            proportions = np.ones(num_cols, dtype=np.float64) / num_cols
            self._configure_env_origins(terrain_generator.terrain_origins, proportions)
            self._flat_patches: dict[str, torch.Tensor] = {}
            self._flat_patch_radii: dict[str, float] = {}
        elif self.cfg.terrain_type == "plane":
            self._import_ground_plane("terrain")
            self._configure_env_origins()
            self._flat_patches = {}
            self._flat_patch_radii = {}
        else:
            raise ValueError(f"Unknown terrain type: {self.cfg.terrain_type}")

        if self.cfg.debug_vis:
            self._add_env_origin_sites()
            self._add_terrain_origin_sites()
