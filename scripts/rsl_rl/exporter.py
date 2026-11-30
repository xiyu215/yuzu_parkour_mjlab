"""Pure-PyTorch JIT policy & depth encoder exporters for mjlab Extreme Parkour (no isaaclab_rl)."""

from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn


class _ParkourTeacherTorchExporter(nn.Module):
    """Exports Teacher actor + estimator using hist_encoding=True (no privileged info needed at inference)."""

    def __init__(self, actor: nn.Module, estimator: nn.Module | None = None, normalizer: nn.Module | None = None):
        super().__init__()
        self.actor = copy.deepcopy(actor)
        self.estimator = copy.deepcopy(estimator) if estimator is not None else None
        self.normalizer = copy.deepcopy(normalizer) if normalizer is not None else nn.Identity()
        self._num_prop = int(actor.num_prop)
        self._num_scan = int(actor.num_scan)
        self._num_priv_explicit = int(actor.num_priv_explicit)
        self._start = self._num_prop + self._num_scan
        self._end = self._start + self._num_priv_explicit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        if self.estimator is not None:
            x[:, self._start : self._end] = self.estimator(x[:, : self._num_prop])
        return self.actor(self.normalizer(x), hist_encoding=True)

    def export(self, path: str, filename: str) -> str:
        os.makedirs(path, exist_ok=True)
        out_path = os.path.join(path, filename)
        self.to("cpu")
        self.eval()
        scripted = torch.jit.script(self)
        scripted.save(out_path)
        return out_path


class _ParkourDeployTorchPolicyExporter(nn.Module):
    """Exports Student depth_actor + estimator taking (obs, scandots_latent)."""

    def __init__(self, actor: nn.Module, estimator: nn.Module, normalizer: nn.Module | None = None):
        super().__init__()
        self.actor = copy.deepcopy(actor)
        self.estimator = copy.deepcopy(estimator)
        self.normalizer = copy.deepcopy(normalizer) if normalizer is not None else nn.Identity()
        self._num_prop = int(actor.num_prop)
        self._num_scan = int(actor.num_scan)
        self._num_priv_explicit = int(actor.num_priv_explicit)
        self._start = self._num_prop + self._num_scan
        self._end = self._start + self._num_priv_explicit

    def forward(self, x: torch.Tensor, scandots_latent: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x[:, self._start : self._end] = self.estimator(x[:, : self._num_prop])
        return self.actor(self.normalizer(x), hist_encoding=True, scandots_latent=scandots_latent)

    def export(self, path: str, filename: str) -> str:
        os.makedirs(path, exist_ok=True)
        out_path = os.path.join(path, filename)
        self.to("cpu")
        self.eval()
        scripted = torch.jit.script(self)
        scripted.save(out_path)
        return out_path


class _ParkourDeployDepthEncoderExporter(nn.Module):
    """Exports Student RecurrentDepthBackbone as TorchScript with stateful GRU hidden_states buffer."""

    def __init__(self, depth_encoder: nn.Module):
        super().__init__()
        enc = copy.deepcopy(depth_encoder)
        self.base_backbone = enc.base_backbone
        self.combination_mlp = enc.combination_mlp
        self.rnn = enc.rnn
        self.output_mlp = enc.output_mlp
        self.register_buffer("hidden_states", torch.zeros(1, 1, enc.recurrent_size))

    def forward(self, depth_image: torch.Tensor, proprioception: torch.Tensor) -> torch.Tensor:
        bsz = depth_image.shape[0]
        if self.hidden_states.shape[1] != bsz:
            self.hidden_states = torch.zeros(
                1, bsz, self.hidden_states.shape[2], dtype=depth_image.dtype, device=depth_image.device
            )
        depth_feat = self.base_backbone(depth_image)
        combined = self.combination_mlp(torch.cat((depth_feat, proprioception), dim=-1))
        out, h_new = self.rnn(combined.unsqueeze(1), self.hidden_states)
        self.hidden_states.copy_(h_new)
        return self.output_mlp(out.squeeze(1))

    @torch.jit.export
    def reset(self) -> None:
        self.hidden_states.zero_()

    def export(self, path: str, filename: str) -> str:
        os.makedirs(path, exist_ok=True)
        out_path = os.path.join(path, filename)
        self.to("cpu")
        self.eval()
        scripted = torch.jit.script(self)
        scripted.save(out_path)
        return out_path


def export_teacher_policy_as_jit(
    actor: nn.Module,
    estimator: nn.Module | None,
    normalizer: nn.Module | None,
    path: str,
    filename: str = "policy.pt",
) -> str:
    exporter = _ParkourTeacherTorchExporter(actor, estimator=estimator, normalizer=normalizer)
    return exporter.export(path, filename)


def export_deploy_policy_as_jit(
    actor: nn.Module,
    estimator: nn.Module,
    depth_encoder: nn.Module,
    normalizer: nn.Module | None,
    path: str,
    filename: str = "policy.pt",
    depth_filename: str = "depth_latest.pt",
) -> tuple[str, str]:
    policy_path = _ParkourDeployTorchPolicyExporter(actor, estimator, normalizer).export(path, filename)
    depth_path = _ParkourDeployDepthEncoderExporter(depth_encoder).export(path, depth_filename)
    return policy_path, depth_path
