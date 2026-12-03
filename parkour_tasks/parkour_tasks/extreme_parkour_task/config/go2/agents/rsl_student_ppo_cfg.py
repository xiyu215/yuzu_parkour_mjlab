"""Student Distillation runner config for Go2 Extreme Parkour in mjlab."""

from .parkour_rl_cfg import (
    ParkourRslRlDepthEncoderCfg,
    ParkourRslRlDistillationAlgorithmCfg,
    ParkourRslRlOnPolicyRunnerCfg,
)


def unitree_go2_parkour_student_rl_cfg() -> ParkourRslRlOnPolicyRunnerCfg:
    return ParkourRslRlOnPolicyRunnerCfg(
        num_steps_per_env=24,
        max_iterations=50000,
        save_interval=100,
        experiment_name="unitree_go2_parkour_student_mjlab",
        depth_encoder=ParkourRslRlDepthEncoderCfg(
            hidden_dims=512,
            learning_rate=1e-3,
            num_steps_per_env=24 * 5,
        ),
        algorithm=ParkourRslRlDistillationAlgorithmCfg(),
    )
