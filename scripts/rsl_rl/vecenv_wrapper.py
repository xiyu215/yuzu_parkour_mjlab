"""VecEnv wrapper bridging ParkourManagerBasedRlEnv (mjlab) to OnPolicyRunnerWithExtractor."""

from __future__ import annotations

from typing import Any

import torch
from rsl_rl.env import VecEnv

from parkour_mjlab.envs import ParkourManagerBasedRlEnv


class ParkourRslRlVecEnvWrapper(VecEnv):
    """Wraps ParkourManagerBasedRlEnv to match OnPolicyRunnerWithExtractor's (obs, extras) API."""

    def __init__(self, env: ParkourManagerBasedRlEnv, clip_actions: float | None = None):
        if not isinstance(env.unwrapped, ParkourManagerBasedRlEnv):
            raise ValueError(f"Expected ParkourManagerBasedRlEnv, got {type(env)}")
        self.env = env
        self.clip_actions = clip_actions
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length
        self.num_actions = self.unwrapped.action_manager.total_action_dim
        self.num_obs = self.unwrapped.observation_manager.group_obs_dim["policy"][0]
        if "critic" in self.unwrapped.observation_manager.group_obs_dim:
            self.num_privileged_obs = self.unwrapped.observation_manager.group_obs_dim["critic"][0]
        else:
            self.num_privileged_obs = 0
        self.env.reset()

    @property
    def cfg(self) -> Any:
        return self.unwrapped.cfg

    @property
    def render_mode(self) -> str | None:
        return self.env.render_mode

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def unwrapped(self) -> ParkourManagerBasedRlEnv:
        return self.env.unwrapped

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.unwrapped.episode_length_buf = value

    def get_observations(self) -> tuple[torch.Tensor, dict[str, Any]]:
        obs_dict = self.unwrapped.get_observations()
        return obs_dict["policy"], {"observations": obs_dict}

    def reset(self) -> tuple[torch.Tensor, dict[str, Any]]:
        obs_dict, extras = self.env.reset()
        extras["observations"] = obs_dict
        return obs_dict["policy"], extras

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        dones = (terminated | truncated).to(dtype=torch.long)
        extras["observations"] = obs_dict
        if not self.cfg.is_finite_horizon:
            extras["time_outs"] = truncated & ~terminated
        return obs_dict["policy"], rew, dones, extras

    def close(self) -> None:
        self.env.close()
