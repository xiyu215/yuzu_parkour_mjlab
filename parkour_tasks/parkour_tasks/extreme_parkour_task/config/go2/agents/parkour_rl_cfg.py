"""Dataclass RL runner/policy/algorithm configs for Parkour in mjlab (no IsaacLab @configclass)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ParkourRslRlStateHistEncoderCfg:
    class_name: str = "StateHistoryEncoder"
    channel_size: int = 10


@dataclass
class ParkourRslRlActorCfg:
    class_name: str = "Actor"
    num_priv_explicit: int = 9
    num_priv_latent: int = 29
    num_prop: int = 53
    num_scan: int = 132
    num_hist: int = 10
    state_history_encoder: ParkourRslRlStateHistEncoderCfg = field(
        default_factory=ParkourRslRlStateHistEncoderCfg
    )


@dataclass
class ParkourRslRlPpoActorCriticCfg:
    class_name: str = "ActorCriticRMA"
    init_noise_std: float = 1.0
    min_noise_std: float = 0.05
    max_noise_std: float = 1.0
    noise_std_type: str = "scalar"
    actor_hidden_dims: list[int] = field(default_factory=lambda: [512, 256, 128])
    critic_hidden_dims: list[int] = field(default_factory=lambda: [512, 256, 128])
    scan_encoder_dims: list[int] = field(default_factory=lambda: [128, 64, 32])
    priv_encoder_dims: list[int] = field(default_factory=lambda: [64, 20])
    activation: str = "elu"
    tanh_encoder_output: bool = False
    actor: ParkourRslRlActorCfg = field(default_factory=ParkourRslRlActorCfg)


@dataclass
class ParkourRslRlEstimatorCfg:
    class_name: str = "DefaultEstimator"
    train_with_estimated_states: bool = True
    learning_rate: float = 1e-4
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64])
    num_priv_explicit: int = 9
    priv_states_dim: int = 9
    num_prop: int = 53
    num_scan: int = 132


@dataclass
class ParkourRslRlDepthEncoderCfg:
    backbone_class_name: str = "DepthOnlyFCBackbone58x87"
    encoder_class_name: str = "RecurrentDepthBackbone"
    depth_shape: tuple[int, int] = (87, 58)
    hidden_dims: int = 512
    learning_rate: float = 1e-3
    num_steps_per_env: int = 24 * 5
    num_prop: int = 53


@dataclass
class ParkourRslRlPpoAlgorithmCfg:
    class_name: str = "PPOWithExtractor"
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.0035
    desired_kl: float = 0.01
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 2e-4
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 1.0
    dagger_update_freq: int = 20
    priv_reg_coef_schedual: list[float] = field(default_factory=lambda: [0.0, 0.1, 2000.0, 3000.0])


@dataclass
class ParkourRslRlDistillationAlgorithmCfg:
    class_name: str = "DistillationWithExtractor"
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.01
    desired_kl: float = 0.01
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 2e-4
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 1.0


@dataclass
class ParkourRslRlOnPolicyRunnerCfg:
    seed: int = 42
    device: str = "cuda:0"
    num_steps_per_env: int = 24
    max_iterations: int = 50000
    empirical_normalization: bool = False
    save_interval: int = 100
    experiment_name: str = "unitree_go2_parkour_mjlab"
    run_name: str = ""
    logger: str = "tensorboard"
    resume: bool = False
    load_run: str = ".*"
    load_checkpoint: str = "model_.*.pt"
    clip_actions: float | None = None
    policy: ParkourRslRlPpoActorCriticCfg = field(default_factory=ParkourRslRlPpoActorCriticCfg)
    estimator: ParkourRslRlEstimatorCfg = field(default_factory=ParkourRslRlEstimatorCfg)
    depth_encoder: ParkourRslRlDepthEncoderCfg | None = None
    algorithm: Any = field(default_factory=ParkourRslRlPpoAlgorithmCfg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
