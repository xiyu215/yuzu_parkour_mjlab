"""Unitree Go2 Student Extreme Parkour environment configs (with MuJoCo depth camera)."""

from __future__ import annotations

from mjlab.scene import SceneCfg
from mjlab.sensor import CameraSensorCfg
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
    make_student_observations_cfg,
    make_student_rewards_cfg,
    make_teacher_rewards_cfg,
    make_terminations_cfg,
)
from .parkour_teacher_cfg import make_base_parkour_sensors


def unitree_go2_student_parkour_env_cfg(
    *,
    play: bool = False,
    eval_mode: bool = False,
    num_envs: int = 192,
    num_rows: int = 10,
    num_cols: int = 20,
) -> ParkourManagerBasedRlEnvCfg:
    """Build Unitree Go2 Student Extreme Parkour env config with depth CameraSensorCfg."""
    if eval_mode or play:
        num_rows = 5
        num_cols = 5
        num_envs = 16 if play else 64

    terrain_gen = make_extreme_parkour_terrains_cfg(
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=0.1,
        curriculum=True,
        difficulty_range=(0.7, 1.0) if play else (0.0, 1.0),
        random_difficulty=(eval_mode or play),
    )
    for key, sub in terrain_gen.sub_terrains.items():
        sub.horizontal_scale = 0.1
        if play:
            if key == "parkour_flat":
                sub.proportion = 0.0
            else:
                sub.proportion = 0.2
                sub.noise_range = (0.02, 0.02)
        elif eval_mode:
            if key in ("parkour_flat", "parkour_demo"):
                sub.proportion = 0.0
            else:
                sub.proportion = 0.25
                sub.noise_range = (0.02, 0.02)
        else:
            train_props = {
                "parkour_gap": 0.25,
                "parkour": 0.20,
                "parkour_step": 0.20,
                "parkour_hurdle": 0.20,
                "parkour_flat": 0.15,
                "parkour_demo": 0.0,
            }
            if key in train_props:
                sub.proportion = train_props[key]
            if key != "parkour":
                sub.y_range = (-0.1, 0.1)

    # Wrap the depth_camera defined on robot/base in go2_constants.py so dr.cam_quat works natively.
    depth_camera = CameraSensorCfg(
        name="depth_camera",
        camera_name="robot/depth_camera",
        fovy=58.0,
        width=106,
        height=60,
        data_types=("depth",),
        use_textures=False,
        use_shadows=False,
        enabled_geom_groups=(0,),  # 瀵归綈鍘熺増 mesh_prim_paths=["/World/ground"]
    )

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
        sensors=make_base_parkour_sensors() + (depth_camera,),
    )

    commands = make_commands_cfg()
    if eval_mode or play:
        commands["base_velocity"].resampling_time_range = (60.0, 60.0)
    else:
        commands["base_velocity"].ranges.lin_vel_x = (0.3, 1.0)

    return ParkourManagerBasedRlEnvCfg(
        decimation=10,
        episode_length_s=60.0 if play else 20.0,
        scene=scene_cfg,
        observations=make_student_observations_cfg(),
        actions=make_actions_cfg(use_delay=True, history_length=8),
        commands=commands,
        parkours=make_parkours_cfg(debug_vis=play),
        # Match original: eval/play use full TeacherRewardsCfg for evaluation metrics.
        rewards=make_teacher_rewards_cfg() if (eval_mode or play) else make_student_rewards_cfg(),
        terminations=make_terminations_cfg(),
        events=make_events_cfg(
            include_camera_dr=not (eval_mode or play),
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
