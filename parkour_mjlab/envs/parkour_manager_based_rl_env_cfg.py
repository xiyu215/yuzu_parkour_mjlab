"""Configuration dataclass for ParkourManagerBasedRlEnv."""

from __future__ import annotations

from dataclasses import dataclass, field

from mjlab.envs import ManagerBasedRlEnvCfg
from parkour_mjlab.managers import ParkourTermCfg


@dataclass(kw_only=True)
class ParkourManagerBasedRlEnvCfg(ManagerBasedRlEnvCfg):
    """ManagerBasedRlEnvCfg extended with parkour waypoint manager terms."""

    parkours: dict[str, ParkourTermCfg] = field(default_factory=dict)
