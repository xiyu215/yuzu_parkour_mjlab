"""Configuration base class for ParkourManager terms."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from parkour_mjlab.envs import ParkourManagerBasedRlEnv
    from .parkour_manager import ParkourTerm


@dataclass(kw_only=True)
class ParkourTermCfg(abc.ABC):
    """Base configuration for a parkour waypoint/goal term."""

    debug_vis: bool = False

    @abc.abstractmethod
    def build(self, env: ParkourManagerBasedRlEnv) -> ParkourTerm:
        raise NotImplementedError
