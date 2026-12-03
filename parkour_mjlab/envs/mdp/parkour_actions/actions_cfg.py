"""Configuration for DelayedJointPositionAction in mjlab."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mjlab.envs.mdp.actions import JointPositionActionCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from .joint_actions import DelayedJointPositionAction


@dataclass(kw_only=True)
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """JointPositionActionCfg with configurable step delay queue and action history buffer."""

    delay_update_global_steps: int = 24 * 8000
    history_length: int = 8
    action_delay_steps: list[int] = field(default_factory=lambda: [1, 1])
    use_delay: bool = True

    def build(self, env: ManagerBasedRlEnv) -> DelayedJointPositionAction:
        from .joint_actions import DelayedJointPositionAction

        return DelayedJointPositionAction(self, env)
