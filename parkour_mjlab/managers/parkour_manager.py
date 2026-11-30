"""ParkourManager and ParkourTerm for managing per-env parkour waypoints and terrain bindings."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any

import torch
from prettytable import PrettyTable

from mjlab.managers.manager_base import ManagerBase, ManagerTermBase

from .parkour_manager_term_cfg import ParkourTermCfg

if TYPE_CHECKING:
    from mjlab.viewer.debug_visualizer import DebugVisualizer
    from parkour_mjlab.envs import ParkourManagerBasedRlEnv


class ParkourTerm(ManagerTermBase):
    """Base class for parkour terms (waypoint/goal tracking)."""

    def __init__(self, cfg: ParkourTermCfg, env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        super().__init__(env)
        self.metrics: dict[str, torch.Tensor] = {}

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)[env_ids]

        extras: dict[str, float] = {}
        for metric_name, metric_value in self.metrics.items():
            extras[f"Metrics/parkour/{metric_name}"] = float(torch.mean(metric_value).item())
            metric_value[env_ids] = 0.0

        if len(env_ids) > 0:
            self._resample_command(env_ids)
        return extras

    def compute(self, dt: float) -> None:
        del dt
        self._update_command()
        self._update_metrics()

    def __call__(self) -> None:
        pass

    def debug_vis(self, visualizer: DebugVisualizer) -> None:
        if self.cfg.debug_vis:
            self._debug_vis_impl(visualizer)

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        pass

    @abc.abstractmethod
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def _update_command(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def _update_metrics(self) -> None:
        raise NotImplementedError


class ParkourManager(ManagerBase):
    """Manager orchestrating ParkourTerm instances (e.g. ``base_parkour``)."""

    _env: ParkourManagerBasedRlEnv

    def __init__(self, cfg: dict[str, ParkourTermCfg], env: ParkourManagerBasedRlEnv):
        self.cfg = cfg
        self._terms: dict[str, ParkourTerm] = {}
        super().__init__(env)

    def __str__(self) -> str:
        msg = f"<ParkourManager> contains {len(self._terms)} active terms.\n"
        table = PrettyTable()
        table.title = "Active Parkour Terms"
        table.field_names = ["Index", "Name", "Type"]
        for i, (name, term) in enumerate(self._terms.items()):
            table.add_row([i, name, type(term).__name__])
        msg += table.get_string() + "\n"
        return msg

    @property
    def active_terms(self) -> list[str]:
        return list(self._terms.keys())

    def get_term(self, name: str) -> ParkourTerm:
        return self._terms[name]

    def reset(self, env_ids: torch.Tensor | None = None) -> dict[str, Any]:
        extras: dict[str, Any] = {}
        for term in self._terms.values():
            extras.update(term.reset(env_ids))
        return extras

    def compute(self, dt: float) -> None:
        for term in self._terms.values():
            term.compute(dt)

    def __call__(self) -> None:
        for term in self._terms.values():
            term()

    def debug_vis(self, visualizer: DebugVisualizer) -> None:
        for term in self._terms.values():
            term.debug_vis(visualizer)

    def _prepare_terms(self) -> None:
        for name, term_cfg in self.cfg.items():
            if term_cfg is None:
                continue
            if not isinstance(term_cfg, ParkourTermCfg):
                raise TypeError(
                    f"Configuration for parkour term '{name}' is not ParkourTermCfg: {type(term_cfg)}"
                )
            self._terms[name] = term_cfg.build(self._env)
