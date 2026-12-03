"""Configuration for ParkourEvent waypoint tracker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from parkour_mjlab.managers import ParkourTermCfg

if TYPE_CHECKING:
    from parkour_mjlab.envs import ParkourManagerBasedRlEnv
    from .parkour_event import ParkourEvent


@dataclass(kw_only=True)
class ParkourEventsCfg(ParkourTermCfg):
    """Configuration for ParkourEvent."""

    entity_name: str = "robot"
    num_future_goal_obs: int = 2
    reach_goal_delay: float = 0.1
    next_goal_threshold: float = 0.2
    enable_distance_level_curriculum: bool = True
    reset_offset: float = 3.0

    def build(self, env: ParkourManagerBasedRlEnv) -> ParkourEvent:
        from .parkour_event import ParkourEvent

        return ParkourEvent(self, env)
