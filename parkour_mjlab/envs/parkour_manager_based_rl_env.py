"""ParkourManagerBasedRlEnv and ParkourScene ported to mjlab ManagerBasedRlEnv."""

from __future__ import annotations

import warnings
from typing import Any

import torch
from prettytable import PrettyTable

from mjlab.envs import ManagerBasedRlEnv, types
from mjlab.managers.action_manager import ActionManager
from mjlab.managers.command_manager import CommandManager, NullCommandManager
from mjlab.managers.curriculum_manager import CurriculumManager, NullCurriculumManager
from mjlab.managers.event_manager import EventManager
from mjlab.managers.metrics_manager import MetricsManager, NullMetricsManager
from mjlab.managers.observation_manager import ObservationManager
from mjlab.managers.recorder_manager import NullRecorderManager, RecorderManager
from mjlab.managers.termination_manager import TerminationManager
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation
from mjlab.terrains.terrain_entity import TerrainEntity
from mjlab.utils.logging import print_info
from mjlab.utils.spec import non_default_option_fields
try:
    from mjlab.utils.spec import attach_unprefixed
except ImportError:
    def attach_unprefixed(parent, child, frame):
        return parent.attach(child, prefix="", frame=frame)
from mjlab.viewer.offscreen_renderer import OffscreenRenderer

from parkour_mjlab.managers import ParkourManager, ParkourRewardManager
from parkour_mjlab.terrains import ParkourTerrainEntity, ParkourTerrainEntityCfg

from .parkour_manager_based_rl_env_cfg import ParkourManagerBasedRlEnvCfg


class ParkourScene(Scene):
    """Scene subclass that instantiates ParkourTerrainEntity for ParkourTerrainEntityCfg."""

    def _add_terrain(self) -> None:
        if self._cfg.terrain is None:
            return
        self._cfg.terrain.num_envs = self._cfg.num_envs
        self._cfg.terrain.env_spacing = self._cfg.env_spacing
        if isinstance(self._cfg.terrain, ParkourTerrainEntityCfg):
            terrain: TerrainEntity = ParkourTerrainEntity(self._cfg.terrain, device=self._device)
        else:
            terrain = TerrainEntity(self._cfg.terrain, device=self._device)
        self._terrain = terrain
        self._entities["terrain"] = terrain
        non_default = non_default_option_fields(terrain.spec.option)
        if non_default:
            fields = ", ".join(non_default)
            warnings.warn(
                f"Terrain has non-default <option> fields ({fields}) that will not be"
                " propagated by MjSpec.attach(). Use MujocoCfg instead.",
                stacklevel=2,
            )
        frame = self._spec.worldbody.add_frame()
        attach_unprefixed(self._spec, terrain.spec, frame)


class ParkourManagerBasedRlEnv(ManagerBasedRlEnv):
    """ManagerBasedRlEnv extended with ParkourManager, ParkourRewardManager, and ParkourScene."""

    cfg: ParkourManagerBasedRlEnvCfg

    def __init__(
        self,
        cfg: ParkourManagerBasedRlEnvCfg,
        device: str,
        render_mode: str | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.cfg = cfg
        if self.cfg.seed is not None:
            self.cfg.seed = self.seed(self.cfg.seed)
        self._sim_step_counter = 0
        self.extras: dict[str, Any] = {}
        self.obs_buf: dict[str, Any] = {}
        self._manual_reset_pending = torch.zeros(
            self.cfg.scene.num_envs, dtype=torch.bool, device=device
        )
        self._command_dt = torch.zeros(self.cfg.scene.num_envs, device=device)

        # Build ParkourScene so ParkourTerrainEntity is constructed.
        self.scene = ParkourScene(self.cfg.scene, device=device)
        self.sim = Simulation(
            num_envs=self.scene.num_envs,
            cfg=self.cfg.sim,
            spec=self.scene.spec,
            variant_info=self.scene.collect_variant_info(),
            device=device,
        )
        self.scene.initialize(
            mj_model=self.sim.mj_model,
            model=self.sim.model,
            data=self.sim.data,
        )
        if hasattr(self.sim, "add_data_listener") and hasattr(self.scene, "invalidate_sensor_caches"):
            self.sim.add_data_listener(self.scene.invalidate_sensor_caches)
        if self.scene.sensor_context is not None:
            self.sim.set_sensor_context(self.scene.sensor_context)

        print_info("")
        table = PrettyTable()
        table.title = "Parkour Environment (mjlab)"
        table.field_names = ["Property", "Value"]
        table.align["Property"] = "l"
        table.align["Value"] = "l"
        table.add_row(["Number of environments", self.num_envs])
        table.add_row(["Environment device", self.device])
        table.add_row(["Environment seed", self.cfg.seed])
        table.add_row(["Physics step-size", self.physics_dt])
        table.add_row(["Environment step-size", self.step_dt])
        print_info(table.get_string())
        print_info("")

        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(
            cfg.scene.num_envs, device=device, dtype=torch.long
        )
        self.render_mode = render_mode
        self._offline_renderer: OffscreenRenderer | None = None
        if self.render_mode == "rgb_array":
            renderer = OffscreenRenderer(
                model=self.sim.mj_model,
                cfg=self.cfg.viewer,
                scene=self.scene,
                sim_model=self.sim.model,
                expanded_fields=self.sim.expanded_fields,
            )
            renderer.initialize()
            self._offline_renderer = renderer
        self.metadata["render_fps"] = 1.0 / self.step_dt

        self.load_managers()
        self.setup_manager_visualizers()

    def load_managers(self) -> None:
        self.event_manager = EventManager(self.cfg.events, self)
        print_info(f"[INFO] {self.event_manager}")
        self.sim.expand_model_fields(self.event_manager.domain_randomization_fields)

        if len(self.cfg.commands) > 0:
            self.command_manager = CommandManager(self.cfg.commands, self)
        else:
            self.command_manager = NullCommandManager()
        print_info(f"[INFO] {self.command_manager}")

        # ParkourManager must load before ObservationManager & RewardManager.
        self.parkour_manager = ParkourManager(self.cfg.parkours, self)
        print_info(f"[INFO] {self.parkour_manager}")

        self.action_manager = ActionManager(self.cfg.actions, self)
        print_info(f"[INFO] {self.action_manager}")
        self.observation_manager = ObservationManager(self.cfg.observations, self)
        print_info(f"[INFO] {self.observation_manager}")

        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        print_info(f"[INFO] {self.termination_manager}")
        self.reward_manager = ParkourRewardManager(
            self.cfg.rewards, self, scale_by_dt=self.cfg.scale_rewards_by_dt
        )
        print_info(f"[INFO] {self.reward_manager}")

        if len(self.cfg.curriculum) > 0:
            self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
        else:
            self.curriculum_manager = NullCurriculumManager()
        print_info(f"[INFO] {self.curriculum_manager}")

        if len(self.cfg.metrics) > 0:
            self.metrics_manager = MetricsManager(self.cfg.metrics, self)
        else:
            self.metrics_manager = NullMetricsManager()
        if len(self.cfg.recorders) > 0:
            self.recorder_manager = RecorderManager(self.cfg.recorders, self)
        else:
            self.recorder_manager = NullRecorderManager()

        self._configure_gym_env_spaces()

        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

    def step(self, action: torch.Tensor) -> types.VecEnvStepReturn:
        self.extras["log"] = dict()
        self.action_manager.process_action(action.to(self.device))

        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(dt=self.physics_dt)
            self.metrics_manager.compute_substep()

        # Update parkour waypoints/target_yaw before termination and reward.
        self.parkour_manager.compute(dt=self.step_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs

        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        self.metrics_manager.compute()

        if "step" in self.event_manager.available_modes:
            self.event_manager.apply(mode="step", dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        goals = self.parkour_manager.get_term("base_parkour").cur_goal_idx
        self.extras["terminal_goal_idx"] = goals[reset_env_ids]
        if len(reset_env_ids) > 0 and self.cfg.auto_reset:
            self._reset_idx(reset_env_ids)
            self.scene.write_data_to_sim()

        self.sim.forward()
        self.command_manager.compute(dt=self.step_dt)
        self.parkour_manager()
        self.sim.sense()
        if len(reset_env_ids) > 0 and self.cfg.auto_reset:
            self._refresh_after_sense(reset_env_ids)

        self.obs_buf = self.observation_manager.compute(update_history=True)
        return (
            self.obs_buf,
            self.reward_buf,
            self.reset_terminated,
            self.reset_time_outs,
            self.extras,
        )

    def _reset_idx(self, env_ids: torch.Tensor | None = None) -> None:
        # 1. Curriculum FIRST: LP-ACRL reads finished _episode_sums and writes new terrain_levels/types.
        self.curriculum_manager.compute(env_ids=env_ids)
        # 2. Reset sim & scene.
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        # 3. Parkour manager refreshes env_origins, env_goals, env_per_terrain_name from new levels/types.
        info = self.parkour_manager.reset(env_ids)
        self.extras["log"].update(info)
        # 4. Reset events spawn robot at updated env_origins.
        if "reset" in self.event_manager.available_modes:
            env_step_count = self._sim_step_counter // self.cfg.decimation
            self.event_manager.apply(
                mode="reset", env_ids=env_ids, global_env_step_count=env_step_count
            )
        # 5. Reset remaining managers (reward_manager zeros _episode_sums here).
        for mgr in (
            self.observation_manager,
            self.action_manager,
            self.reward_manager,
            self.metrics_manager,
            self.curriculum_manager,
            self.command_manager,
            self.event_manager,
            self.termination_manager,
        ):
            info = mgr.reset(env_ids)
            if info:
                self.extras["log"].update(info)
        self.episode_length_buf[env_ids] = 0
        self._manual_reset_pending[env_ids] = False

    def get_observations(self) -> dict[str, Any]:
        """Return cached post-reset/post-step observations without double-stepping stateful history buffers."""
        if self.obs_buf:
            return self.obs_buf
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf

    def _refresh_after_sense(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        # 1) Refresh ParkourEvent relative target vectors and target_yaw from new spawn pose.
        parkour_term = self.parkour_manager.get_term("base_parkour")
        robot_root_pos_w = parkour_term.robot.data.root_link_pos_w[:, :2] - parkour_term.env_origins[:, :2]
        parkour_term._update_target_vectors(robot_root_pos_w)
        # 2) Refresh observation term caches using post-sense sensor readings.
        for group_terms in self.observation_manager._group_obs_term_cfgs.values():
            for term_cfg in group_terms:
                fn = term_cfg.func
                if hasattr(fn, "post_sense_reset"):
                    fn.post_sense_reset(env_ids)

    def reset(
        self,
        *,
        seed: int | None = None,
        env_ids: torch.Tensor | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[types.VecEnvObs, dict]:
        del options  # Unused.
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        if seed is not None:
            self.seed(seed)
        self.extras["log"] = dict()
        self._reset_idx(env_ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.command_manager.compute(dt=0.0)
        self.sim.sense()
        self._refresh_after_sense(env_ids)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        self.recorder_manager.record_post_reset(env_ids)
        return self.obs_buf, self.extras
