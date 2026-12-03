"""Unitree Go2 Teacher Extreme Parkour environment configs for mjlab."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import torch

from mjlab.scene import SceneCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    RayCastSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig

from parkour_mjlab.assets import get_go2_robot_cfg
from parkour_mjlab.envs import ParkourManagerBasedRlEnvCfg
from parkour_mjlab.terrains import ParkourTerrainEntityCfg
from parkour_mjlab.terrains.extreme_parkour.config.parkour import (
    make_extreme_parkour_terrains_cfg,
)

from .parkour_mdp_cfg import (
    make_actions_cfg,
    make_commands_cfg,
    make_events_cfg,
    make_parkours_cfg,
    make_teacher_observations_cfg,
    make_teacher_rewards_cfg,
    make_terminations_cfg,
)


@dataclass
class ParkourGridPatternCfg(GridPatternCfg):
    """GridPatternCfg with 3D offset rotated by yaw only (matches IsaacLab RayCasterCfg offset=(0.375, 0, 20))."""

    offset: tuple[float, float, float] = (0.375, 0.0, 20.0)

    def generate_rays(
        self, mj_model: mujoco.MjModel | None, device: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        local_offsets, local_directions = super().generate_rays(mj_model, device)
        local_offsets[:, 0] += self.offset[0]
        local_offsets[:, 1] += self.offset[1]
        local_offsets[:, 2] += self.offset[2]
        return local_offsets, local_directions


def make_base_parkour_sensors() -> tuple:
    """Common Teacher/Student sensors: 132-ray overhead height scanner, foot contacts, undesired body contacts."""
    height_scanner = RayCastSensorCfg(
        name="height_scanner",
        frame=ObjRef(type="body", name="base", entity="robot"),
        pattern=ParkourGridPatternCfg(
            size=(1.65, 1.5),
            resolution=0.15,
            direction=(0.0, 0.0, -1.0),
            offset=(0.375, 0.0, 20.0),
        ),
        ray_alignment="yaw",
        max_distance=30.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),  # 浠呮壂鎻?group=0 (terrain hfields)锛屽交搴曟帓闄ゆ満鍣ㄤ汉鑷韩鍥涜偄缃戞牸
    )
    foot_contacts = ContactSensorCfg(
        name="foot_contacts",
        primary=ContactMatch(mode="geom", pattern=("FL", "FR", "RL", "RR"), entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    undesired_contacts = ContactSensorCfg(
        name="undesired_contacts",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(base|.*_thigh|.*_calf)_col_\d+$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )
    return (height_scanner, foot_contacts, undesired_contacts)


def unitree_go2_teacher_parkour_env_cfg(
    *,
    play: bool = False,
    eval_mode: bool = False,
    num_envs: int = 4096,
    num_rows: int = 10,
    num_cols: int = 40,
) -> ParkourManagerBasedRlEnvCfg:
    """Build Unitree Go2 Teacher Extreme Parkour env config."""
    if eval_mode or play:
        num_rows = 5
        num_cols = 5
        num_envs = 16 if play else 256

    terrain_gen = make_extreme_parkour_terrains_cfg(
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=0.1,
        curriculum=True,
        difficulty_range=(0.7, 1.0) if play else (0.0, 1.0),
        random_difficulty=(eval_mode or play),
    )
    if play:
        for key, sub in terrain_gen.sub_terrains.items():
            if key == "parkour_flat":
                sub.proportion = 0.0
            else:
                sub.proportion = 0.2
                sub.noise_range = (0.02, 0.02)
    elif eval_mode:
        for key, sub in terrain_gen.sub_terrains.items():
            if key in ("parkour", "parkour_hurdle", "parkour_step", "parkour_gap"):
                sub.proportion = 0.25
                sub.noise_range = (0.02, 0.02)
            else:
                sub.proportion = 0.0
    else:
        # Training: allocate 25% gap + 15% flat for crisp gap jumping without losing clean flat trotting.
        train_props = {
            "parkour_gap": 0.25,
            "parkour": 0.20,
            "parkour_step": 0.20,
            "parkour_hurdle": 0.20,
            "parkour_flat": 0.15,
            "parkour_demo": 0.0,
        }
        for key, sub in terrain_gen.sub_terrains.items():
            if key in train_props:
                sub.proportion = train_props[key]
            if key == "parkour_gap":
                sub.gap_depth = (0.75, 1.0)
            elif key == "parkour":
                sub.pit_depth = (0.75, 1.0)

    scene_cfg = SceneCfg(
        num_envs=num_envs,
        env_spacing=1.0,
        terrain=ParkourTerrainEntityCfg(
            terrain_type="generator",
            terrain_generator=terrain_gen,
            max_init_terrain_level=2,
            debug_vis=False,
        ),
        entities={"robot": get_go2_robot_cfg()},
        sensors=make_base_parkour_sensors(),
    )

    commands = make_commands_cfg()
    if eval_mode or play:
        commands["base_velocity"].resampling_time_range = (60.0, 60.0)
    else:
        commands["base_velocity"].ranges.lin_vel_x = (0.3, 1.0)

    cfg = ParkourManagerBasedRlEnvCfg(
        decimation=10,
        episode_length_s=60.0 if play else 20.0,
        scene=scene_cfg,
        observations=make_teacher_observations_cfg(),
        # Teacher disables action delay (matching original parkour_teacher_cfg.py:61-62).
        actions=make_actions_cfg(use_delay=False, history_length=1),
        commands=commands,
        parkours=make_parkours_cfg(debug_vis=play),
        rewards=make_teacher_rewards_cfg(reward_waypoints=not (eval_mode or play)),
        terminations=make_terminations_cfg(),
        events=make_events_cfg(
            include_camera_dr=False,
            enable_dr=not (eval_mode or play),
            enable_push=not play,
            push_interval=(6.0, 6.0) if eval_mode else (8.0, 8.0),
        ),
        curriculum={},
        sim=SimulationCfg(
            nconmax=None,
            njmax=512,
            mujoco=MujocoCfg(
                timestep=0.002,
                iterations=100,
                ls_iterations=50,
            ),
        ),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base",
            distance=3.0,
            elevation=-20.0,
            azimuth=90.0,
        ),
    )
    return cfg
