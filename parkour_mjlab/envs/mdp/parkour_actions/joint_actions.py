"""DelayedJointPositionAction ported to mjlab JointPositionAction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from .actions_cfg import DelayedJointPositionActionCfg


class DelayedJointPositionAction(JointPositionAction):
    """Joint position action with configurable delay buffer and raw-action clipping."""

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        self._action_history_buf = torch.zeros(
            self.num_envs, cfg.history_length, self._num_targets, device=self.device, dtype=torch.float32
        )
        self._unclipped_actions = torch.zeros(
            self.num_envs, self._num_targets, device=self.device, dtype=torch.float32
        )
        self._delay_update_global_steps = max(int(cfg.delay_update_global_steps), 1)
        self._action_delay_steps = list(cfg.action_delay_steps)
        self._use_delay = bool(cfg.use_delay)
        init_delay = self._action_delay_steps[0] if len(self._action_delay_steps) > 0 else 0
        self.delay = torch.tensor(init_delay, device=self.device, dtype=torch.long)

    def process_actions(self, actions: torch.Tensor) -> None:
        if self._env.common_step_counter % self._delay_update_global_steps == 0:
            if len(self._action_delay_steps) > 0:
                self.delay = torch.tensor(
                    self._action_delay_steps.pop(0), device=self.device, dtype=torch.long
                )
        self._unclipped_actions[:] = actions
        if self.cfg.clip is not None:
            clipped = torch.clamp(actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        else:
            clipped = actions
        self._action_history_buf = torch.cat(
            [self._action_history_buf[:, 1:].clone(), clipped[:, None, :].clone()], dim=1
        )
        idx = int(-1 - self.delay.item())
        if self._use_delay:
            self._raw_actions[:] = self._action_history_buf[:, idx]
        else:
            self._raw_actions[:] = clipped
        self._processed_actions = self._raw_actions * self._scale + self._offset

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
        self._unclipped_actions[env_ids] = 0.0
        self._action_history_buf[env_ids, :, :] = 0.0

    @property
    def unclipped_actions(self) -> torch.Tensor:
        return self._unclipped_actions

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def action_history_buf(self) -> torch.Tensor:
        return self._action_history_buf
