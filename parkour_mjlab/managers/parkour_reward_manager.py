"""ParkourRewardManager: clips step reward >= 0 while preserving signed _episode_sums for LP-ACRL."""

from __future__ import annotations

import torch

from mjlab.managers.reward_manager import RewardManager


class ParkourRewardManager(RewardManager):
    """Matches Legged Gym / Extreme Parkour reward clipping while keeping signed per-term sums."""

    def compute(self, dt: float) -> torch.Tensor:
        return super().compute(dt).clamp_min_(0.0)
