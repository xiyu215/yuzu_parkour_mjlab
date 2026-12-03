"""Configuration for UniformParkourCommand in mjlab."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mjlab.managers.command_manager import CommandTermCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from .uniform_parkour_command import UniformParkourCommand


@dataclass(kw_only=True)
class ParkourCommandCfg(CommandTermCfg):
    """Velocity and heading command configuration for parkour."""

    @dataclass
    class Ranges:
        lin_vel_x: tuple[float, float] = (0.3, 0.8)
        heading: tuple[float, float] = (-1.6, 1.6)

    @dataclass
    class Clips:
        lin_vel_clip: float = 0.2
        ang_vel_clip: float = 0.4

    entity_name: str = "robot"
    heading_control_stiffness: float = 0.8
    small_commands_to_zero: bool = True
    ranges: Ranges = field(default_factory=Ranges)
    clips: Clips = field(default_factory=Clips)

    def build(self, env: ManagerBasedRlEnv) -> UniformParkourCommand:
        from .uniform_parkour_command import UniformParkourCommand

        return UniformParkourCommand(self, env)
