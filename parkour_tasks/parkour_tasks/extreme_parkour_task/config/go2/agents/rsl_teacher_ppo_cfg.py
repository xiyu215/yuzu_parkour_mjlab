"""Teacher PPO runner config for Go2 Extreme Parkour in mjlab."""

from .parkour_rl_cfg import (
    ParkourRslRlOnPolicyRunnerCfg,
    ParkourRslRlPpoAlgorithmCfg,
)


def unitree_go2_parkour_teacher_rl_cfg() -> ParkourRslRlOnPolicyRunnerCfg:
    return ParkourRslRlOnPolicyRunnerCfg(
        num_steps_per_env=24,
        max_iterations=50000,
        save_interval=100,
        experiment_name="unitree_go2_parkour_mjlab",
        depth_encoder=None,
        algorithm=ParkourRslRlPpoAlgorithmCfg(),
    )
