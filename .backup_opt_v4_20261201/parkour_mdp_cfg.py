"""Dictionary-based MDP factory functions for Go2 Extreme Parkour in mjlab."""

from __future__ import annotations

import math

from mjlab.envs import mdp as mjlab_mdp
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from parkour_mjlab.envs.mdp import (
    curriculums,
    events,
    observations,
    parkour_actions,
    parkour_commands,
    parkours,
    rewards,
    terminations,
)


def make_commands_cfg() -> dict[str, CommandTermCfg]:
    return {
        "base_velocity": parkour_commands.ParkourCommandCfg(
            entity_name="robot",
            resampling_time_range=(6.0, 6.0),
            heading_control_stiffness=0.8,
            ranges=parkour_commands.ParkourCommandCfg.Ranges(
                lin_vel_x=(0.3, 0.8),
                heading=(-1.6, 1.6),
            ),
            clips=parkour_commands.ParkourCommandCfg.Clips(
                lin_vel_clip=0.2,
                ang_vel_clip=0.4,
            ),
        )
    }


def make_parkours_cfg(reset_offset: float = 3.0, debug_vis: bool = False) -> dict[str, parkours.ParkourEventsCfg]:
    return {
        "base_parkour": parkours.ParkourEventsCfg(
            entity_name="robot",
            reset_offset=reset_offset,
            debug_vis=debug_vis,
        )
    }


def make_curriculum_cfg() -> dict[str, CurriculumTermCfg]:
    return {
        "lp_acrl": curriculums.LPAutomaticCurriculumCfg(
            lin_vel_buckets=[(0.3, 0.5), (0.5, 0.7), (0.7, 1.0), (1.0, 1.2)],
            temperature=5.0,
            stage_length_steps=2400,
            min_samples=32,
            log_per_type_level=True,
        )
    }


def make_teacher_observations_cfg() -> dict[str, ObservationGroupCfg]:
    return {
        "policy": ObservationGroupCfg(
            terms={
                "extreme_parkour_observations": ObservationTermCfg(
                    func=observations.ExtremeParkourObservations,
                    params={
                        "asset_cfg": SceneEntityCfg("robot"),
                        "contact_sensor_name": "foot_contacts",
                        "ray_sensor_name": "height_scanner",
                        "parkour_name": "base_parkour",
                        "history_length": 10,
                    },
                    clip=(-100.0, 100.0),
                )
            },
            concatenate_terms=True,
            enable_corruption=False,
        )
    }


def make_student_observations_cfg() -> dict[str, ObservationGroupCfg]:
    obs = make_teacher_observations_cfg()
    obs["depth_camera"] = ObservationGroupCfg(
        terms={
            "depth_cam": ObservationTermCfg(
                func=observations.image_features,
                params={
                    "camera_sensor_name": "depth_camera",
                    "resize": (58, 87),
                    "buffer_len": 2,
                    "max_distance": 2.0,
                },
            )
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    obs["delta_yaw_ok"] = ObservationGroupCfg(
        terms={
            "deta_yaw_ok": ObservationTermCfg(
                func=observations.obervation_delta_yaw_ok,
                params={
                    "parkour_name": "base_parkour",
                    "threshold": 0.6,
                },
            )
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    return obs


def make_teacher_rewards_cfg(*, reward_waypoints: bool = False) -> dict[str, RewardTermCfg]:
    terms = {
        "reward_collision": RewardTermCfg(
            func=rewards.reward_collision,
            weight=-10.0,
            params={"contact_sensor_name": "undesired_contacts"},
        ),
        "reward_feet_edge": RewardTermCfg(
            func=rewards.reward_feet_edge,
            weight=-1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "contact_sensor_name": "foot_contacts",
                "parkour_name": "base_parkour",
            },
        ),
        "reward_torques": RewardTermCfg(
            func=rewards.reward_torques,
            weight=-1e-5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
        "reward_dof_error": RewardTermCfg(
            func=rewards.reward_dof_error,
            weight=-0.04,
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
        "reward_hip_pos": RewardTermCfg(
            func=rewards.reward_hip_pos,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint",))},
        ),
        "reward_ang_vel_xy": RewardTermCfg(
            func=rewards.reward_ang_vel_xy,
            weight=-0.05,
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
        "reward_action_rate": RewardTermCfg(
            func=rewards.reward_action_rate,
            weight=-0.1,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "parkour_name": "base_parkour",
                "ray_sensor_name": "height_scanner",
                "gap_scale": 0.3,
                "gap_z_thresh": -0.18,
            },
        ),
        "reward_dof_acc": RewardTermCfg(
            func=rewards.reward_dof_acc,
            weight=-2.5e-7,
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
        "reward_lin_vel_z": RewardTermCfg(
            func=rewards.reward_lin_vel_z,
            weight=-1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "parkour_name": "base_parkour",
                "ray_sensor_name": "height_scanner",
                "gap_z_thresh": -0.18,
                "pit_z_thresh": -0.38,
            },
        ),
        "reward_orientation": RewardTermCfg(
            func=rewards.reward_orientation,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "parkour_name": "base_parkour"},
        ),
        "reward_feet_stumble": RewardTermCfg(
            func=rewards.reward_feet_stumble,
            weight=-1.0,
            params={"contact_sensor_name": "foot_contacts"},
        ),
        "reward_tracking_goal_vel": RewardTermCfg(
            func=rewards.reward_tracking_goal_vel,
            weight=1.5,
            params={"asset_cfg": SceneEntityCfg("robot"), "parkour_name": "base_parkour"},
        ),
        "reward_tracking_yaw": RewardTermCfg(
            func=rewards.reward_tracking_yaw,
            weight=0.5,
            params={"asset_cfg": SceneEntityCfg("robot"), "parkour_name": "base_parkour"},
        ),
        "reward_delta_torques": RewardTermCfg(
            func=rewards.reward_delta_torques,
            weight=-1e-7,
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
    }
    if reward_waypoints:
        terms["reward_waypoint"] = RewardTermCfg(func=rewards.reward_waypoint, weight=0.4)
        terms["reward_action_limit"] = RewardTermCfg(
            func=rewards.reward_action_limit,
            weight=-0.05,
            params={"limit": 4.7},
        )
        terms["reward_excess_speed"] = RewardTermCfg(
            func=rewards.reward_excess_speed,
            weight=-1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "parkour_name": "base_parkour",
                "speed_margin": 0.5,
                "min_cap": 1.55,
            },
        )
        terms["reward_feet_in_gap"] = RewardTermCfg(
            func=rewards.reward_feet_in_gap,
            weight=-6.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "parkour_name": "base_parkour",
                "gap_z_thresh": -0.15,
                "pit_z_thresh": -0.40,
            },
        )
    return terms


def make_student_rewards_cfg() -> dict[str, RewardTermCfg]:
    return {
        "reward_collision": RewardTermCfg(
            func=rewards.reward_collision,
            weight=0.0,
            params={"contact_sensor_name": "undesired_contacts"},
        )
    }


def make_terminations_cfg() -> dict[str, TerminationTermCfg]:
    return {
        "nan_detection": TerminationTermCfg(
            func=mjlab_mdp.nan_detection,
            time_out=False,
        ),
        "fall": TerminationTermCfg(func=terminations.fallen),
        "course_complete": TerminationTermCfg(func=terminations.course_complete),
        "time_out": TerminationTermCfg(func=mjlab_mdp.time_out, time_out=True),
    }


def make_events_cfg(
    include_camera_dr: bool = False,
    enable_dr: bool = True,
    enable_push: bool = True,
    push_interval: tuple[float, float] = (8.0, 8.0),
) -> dict[str, EventTermCfg]:
    ev: dict[str, EventTermCfg] = {
        "reset_root_state": EventTermCfg(
            func=events.reset_root_state,
            mode="reset",
            params={"offset": 3.0, "asset_cfg": SceneEntityCfg("robot")},
        ),
        "reset_robot_joints": EventTermCfg(
            func=events.reset_joints_by_scale,
            mode="reset",
            params={
                "position_range": (0.95, 1.05),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
    }
    if enable_dr:
        ev["physics_material"] = EventTermCfg(
            func=mjlab_mdp.dr.geom_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=("FL", "FR", "RL", "RR")),
                "operation": "abs",
                "distribution": "uniform",
                "axes": [0],
                "ranges": (0.6, 2.0),
                "shared_random": True,
            },
        )
        ev["randomize_rigid_body_mass"] = EventTermCfg(
            func=mjlab_mdp.dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "operation": "add",
                "distribution": "uniform",
                "ranges": (-1.0, 3.0),
            },
        )
        ev["randomize_rigid_body_com"] = EventTermCfg(
            func=mjlab_mdp.dr.body_ipos,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "operation": "add",
                "distribution": "uniform",
                "ranges": {0: (-0.02, 0.02), 1: (-0.02, 0.02), 2: (-0.02, 0.02)},
            },
        )
    if include_camera_dr:
        # mjlab dr.cam_quat left-multiplies q_perturb in parent body (robot/base) frame (+X fwd, +Y left, +Z up),
        # so pitching up/down rotates around base +Y (pitch_range).
        ev["random_camera_position"] = EventTermCfg(
            func=mjlab_mdp.dr.cam_quat,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", camera_names=("depth_camera",)),
                "pitch_range": (-math.radians(5.0), math.radians(5.0)),
            },
        )
    if enable_push:
        ev["push_by_setting_velocity"] = EventTermCfg(
            func=events.push_by_setting_velocity,
            mode="interval",
            interval_range_s=push_interval,
            is_global_time=True,
            params={
                "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
    return ev


def make_actions_cfg(
    use_delay: bool = True,
    history_length: int = 8,
) -> dict[str, parkour_actions.DelayedJointPositionActionCfg]:
    return {
        "joint_pos": parkour_actions.DelayedJointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale=0.25,
            use_default_offset=True,
            action_delay_steps=[1, 1],
            delay_update_global_steps=24 * 8000,
            history_length=history_length,
            use_delay=use_delay,
            clip={".*": (-4.8, 4.8)},
        )
    }
