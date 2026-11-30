"""Standalone PPOWithExtractor compatible with rsl-rl-lib 2.x–5.x."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from .actor_critic_with_encoder import ActorCriticRMA
from .rollout_storage import ParkourRolloutStorage


class PPOWithExtractor:
    """PPO with RMA privileged-latent regularization, state estimator, and DAgger history encoder."""

    policy: ActorCriticRMA

    def __init__(
        self,
        policy: ActorCriticRMA,
        estimator: nn.Module,
        estimator_paras: dict,
        num_learning_epochs: int = 1,
        num_mini_batches: int = 1,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.0,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "fixed",
        desired_kl: float = 0.01,
        device: str = "cpu",
        normalize_advantage_per_mini_batch: bool = False,
        rnd_cfg: dict | None = None,
        symmetry_cfg: dict | None = None,
        priv_reg_coef_schedual: list[float] | None = None,
        multi_gpu_cfg: dict | None = None,
    ):
        del rnd_cfg, symmetry_cfg
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        self.rnd = None
        self.symmetry = None
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

        self.policy = policy.to(self.device)
        self.storage: ParkourRolloutStorage | None = None
        self.transition = ParkourRolloutStorage.Transition()
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

        self.estimator: nn.Module = estimator.to(self.device)
        self.priv_states_dim = estimator_paras.get("num_priv_explicit", estimator_paras.get("priv_states_dim", 9))
        self.num_prop = estimator_paras["num_prop"]
        self.num_scan = estimator_paras["num_scan"]
        self.estimator_optimizer = optim.Adam(self.estimator.parameters(), lr=estimator_paras["learning_rate"])
        self.train_with_estimated_states = estimator_paras["train_with_estimated_states"]
        self.hist_encoder_optimizer = optim.Adam(
            self.policy.actor.history_encoder.parameters(), lr=learning_rate
        )
        self.priv_reg_coef_schedual = priv_reg_coef_schedual or [0.0, 0.0, 0.0, 1.0]
        self.counter = 0

    def init_storage(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape: list[int],
        critic_obs_shape: list[int],
        action_shape: list[int],
    ) -> None:
        self.storage = ParkourRolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            action_shape,
            self.device,
            estimator_dim=self.priv_states_dim,
        )

    def act(self, obs: torch.Tensor, critic_obs: torch.Tensor, hist_encoding: bool = False) -> torch.Tensor:
        s0 = self.num_prop + self.num_scan
        self.transition.estimator_targets = obs[:, s0 : s0 + self.priv_states_dim]
        actor_obs = obs
        if self.train_with_estimated_states:
            actor_obs = obs.clone()
            actor_obs[:, s0 : s0 + self.priv_states_dim] = self.estimator(obs[:, : self.num_prop])
        self.transition.actions = self.policy.act(actor_obs, hist_encoding).detach()

        self.transition.values = self.policy.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        self.transition.observations = actor_obs
        self.transition.privileged_observations = critic_obs
        return self.transition.actions

    def process_env_step(self, rewards: torch.Tensor, dones: torch.Tensor, infos: dict) -> None:
        assert self.storage is not None
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if "time_outs" in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
            )
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, last_critic_obs: torch.Tensor) -> None:
        assert self.storage is not None
        last_values = self.policy.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def update(self, hist_encoding: bool = False) -> dict[str, float]:
        assert self.storage is not None
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_priv_reg_loss = 0.0
        mean_entropy = 0.0
        mean_estimator_loss = 0.0

        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs, include_estimator_targets=True
        )
        sched = self.priv_reg_coef_schedual
        priv_reg_stage = min(max((self.counter - sched[2]), 0.0) / max(sched[3], 1e-6), 1.0)
        priv_reg_coef = priv_reg_stage * (sched[1] - sched[0]) + sched[0]

        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
            _rnd_state_batch,
            estimator_targets,
        ) in generator:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            # Estimator update
            priv_states_predicted = self.estimator(obs_batch[:, : self.num_prop])
            estimator_loss = (priv_states_predicted - estimator_targets).pow(2).mean()
            self.estimator_optimizer.zero_grad()
            estimator_loss.backward()
            nn.utils.clip_grad_norm_(self.estimator.parameters(), self.max_grad_norm)
            self.estimator_optimizer.step()

            # Policy & value update
            self.policy.act(obs_batch, hist_encoding=hist_encoding, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy

            # Adaptive KL learning rate schedule
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / (old_sigma_batch + 1e-5) + 1e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch) + 1e-5)
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Privileged-latent regularization
            priv_latent_batch = self.policy.actor.infer_priv_latent(obs_batch)
            with torch.inference_mode():
                hist_latent_batch = self.policy.actor.infer_hist_latent(obs_batch)
            priv_reg_loss = (priv_latent_batch - hist_latent_batch.detach()).norm(p=2, dim=1).mean()

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
                + priv_reg_coef * priv_reg_loss
            )

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if hasattr(self.policy, "clamp_std"):
                self.policy.clamp_std()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_priv_reg_loss += priv_reg_loss.item()
            mean_estimator_loss += estimator_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.storage.clear()
        self.update_counter()
        return {
            "value_function": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "priv_reg": mean_priv_reg_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "estimator": mean_estimator_loss / num_updates,
            "priv_reg_coef": float(priv_reg_coef),
        }

    def update_counter(self) -> None:
        self.counter += 1

    def update_dagger(self) -> float:
        assert self.storage is not None
        mean_hist_latent_loss = 0.0
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (
            obs_batch,
            _critic_obs_batch,
            _actions_batch,
            _target_values_batch,
            _advantages_batch,
            _returns_batch,
            _old_actions_log_prob_batch,
            _old_mu_batch,
            _old_sigma_batch,
            hid_states_batch,
            masks_batch,
            _rnd_state_batch,
        ) in generator:
            with torch.inference_mode():
                self.policy.act(obs_batch, hist_encoding=True, masks=masks_batch, hidden_states=hid_states_batch[0])
                priv_latent_batch = self.policy.actor.infer_priv_latent(obs_batch)
            hist_latent_batch = self.policy.actor.infer_hist_latent(obs_batch)
            hist_latent_loss = (priv_latent_batch.detach() - hist_latent_batch).norm(p=2, dim=1).mean()
            self.hist_encoder_optimizer.zero_grad()
            hist_latent_loss.backward()
            nn.utils.clip_grad_norm_(self.policy.actor.history_encoder.parameters(), self.max_grad_norm)
            self.hist_encoder_optimizer.step()
            mean_hist_latent_loss += hist_latent_loss.item()
        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.storage.clear()
        self.update_counter()
        return mean_hist_latent_loss / num_updates
