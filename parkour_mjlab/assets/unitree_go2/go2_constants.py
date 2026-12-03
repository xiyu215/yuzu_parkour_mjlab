"""Unitree Go2 robot constants and MuJoCo MjSpec builder for mjlab parkour."""

from __future__ import annotations

from pathlib import Path
import math

import mujoco
import numpy as np
import torch

from mjlab.actuator import ActuatorCmd, DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.dc_actuator import dc_motor_clip
from mjlab.actuator.pd_actuator import pd_torque
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

GO2_XML: Path = Path(__file__).parent / "go2.xml"


def forward_pitch_down_camera_quat(pitch_down_deg: float = 20.0) -> tuple[float, float, float, float]:
    """Compute MuJoCo camera quaternion (w,x,y,z) looking along robot +X, pitched down."""
    pitch = math.radians(pitch_down_deg)
    cam_fwd = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
    cam_right = np.array([0.0, -1.0, 0.0])
    cam_up = np.cross(cam_right, cam_fwd)
    R = np.column_stack([cam_right, cam_up, -cam_fwd])
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    return (float(w), float(x), float(y), float(z))

_FOOT_GEOM_NAMES = ("FL", "FR", "RL", "RR")
_CALF_TO_FOOT_SITE = {
    "FL_calf": "FL_foot",
    "FR_calf": "FR_foot",
    "RL_calf": "RL_foot",
    "RR_calf": "RR_foot",
}


def get_spec() -> mujoco.MjSpec:
    """Load Go2 MJCF, add foot sites, name collision geoms, and clear XML motors."""
    assert GO2_XML.exists(), f"Go2 XML not found at {GO2_XML}"
    spec = mujoco.MjSpec.from_file(str(GO2_XML))

    # The parkour actuator configuration supplies all twelve motors.
    for act in list(spec.actuators):
        spec.delete(act)

    # Remove XML keyframes (mjlab builds its own initial_state keyframe).
    for key in list(spec.keys):
        spec.delete(key)

    # MuJoCo Warp MULTICCD requires margin == 0 on all geoms; also clear non-default
    # XML <option> fields so MjSpec.attach() emits no conflict warnings.
    spec.option.impratio = 1.0
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    for cls_name in ("main", "go2", "collision", "foot"):
        d = spec.find_default(cls_name)
        if d is not None:
            d.geom.margin = 0.0
    # Clear XML passive joint damping (go2.xml sets damping="2") so it does not stack on ParkourDcMotor kd=1.0.
    d_go2 = spec.find_default("go2")
    if d_go2 is not None:
        d_go2.joint.damping = [0.0, 0.0, 0.0]
    for jnt in spec.joints:
        if jnt.type != mujoco.mjtJoint.mjJNT_FREE:
            jnt.damping = [0.0, 0.0, 0.0]

    # Add named foot sites on each calf body for exact 3D foot position queries
    # (used by reward_feet_edge), and give explicit names to unnamed collision geoms
    # so undesired-contact sensors can match body/thigh/calf without matching feet.
    for body in spec.bodies:
        if body.name == "base":
            # Forward-mounted depth camera (used by Student CameraSensorCfg and dr.cam_quat).
            body.add_camera(
                name="depth_camera",
                pos=[0.33, 0.0, 0.08],
                quat=list(forward_pitch_down_camera_quat(20.0)),
                fovy=58.0,
                resolution=[106, 60],
            )
        if body.name in _CALF_TO_FOOT_SITE:
            body.add_site(
                name=_CALF_TO_FOOT_SITE[body.name],
                pos=[0.0, 0.0, -0.213],
                size=[0.02, 0.02, 0.02],
                group=4,
            )
        col_idx = 0
        for geom in body.geoms:
            geom.margin = 0.0
            if geom.name in _FOOT_GEOM_NAMES:
                continue
            # Group 3 geoms in go2.xml are collision geoms.
            if not geom.name and geom.group == 3:
                geom.name = f"{body.name}_col_{col_idx}"
                col_idx += 1

    return spec


class ParkourDcMotor(DcMotorActuator):
    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        speed = params["velocity_limit_motor"]
        # Isaac allows zero torque above no-load speed while still allowing braking.
        return dc_motor_clip(
            torque, params["saturation_effort"], speed, params["force_limit"],
            cmd.vel.clamp(-speed, speed),
        )


class ParkourDcMotorCfg(DcMotorActuatorCfg):
    def build(self, entity: Entity, target_ids: list[int], target_names: list[str]) -> ParkourDcMotor:
        return ParkourDcMotor(self, entity, target_ids, target_names)


GO2_HIP_ACTUATOR_CFG = ParkourDcMotorCfg(
    target_names_expr=(".*_hip_joint",),
    stiffness=40.0,
    damping=1.0,
    effort_limit=35.0,
    saturation_effort=35.0,
    velocity_limit=52.4,
    frictionloss=0.0,
    armature=0.01,
)

GO2_THIGH_CALF_ACTUATOR_CFG = ParkourDcMotorCfg(
    target_names_expr=(".*_thigh_joint", ".*_calf_joint"),
    stiffness=40.0,
    damping=1.0,
    effort_limit=40.0,
    saturation_effort=45.0,
    velocity_limit=30.1,
    frictionloss=0.0,
    armature=0.01,
)

GO2_INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.40),
    joint_pos={
        ".*L_hip_joint": 0.1,
        ".*R_hip_joint": -0.1,
        "F[L,R]_thigh_joint": 0.8,
        "R[L,R]_thigh_joint": 1.0,
        ".*_calf_joint": -1.5,
    },
    joint_vel={".*": 0.0},
)

_FOOT_REGEX = r"^(FL|FR|RL|RR)$"
_BODY_COL_REGEX = r".*_col_\d+$"

GO2_FULL_COLLISION = CollisionCfg(
    geom_names_expr=(_FOOT_REGEX, _BODY_COL_REGEX),
    contype=1,
    conaffinity=1,
    solref=(0.01, 1.0),
    condim={_FOOT_REGEX: 3, _BODY_COL_REGEX: 1},
    priority={_FOOT_REGEX: 1, ".*": 0},
    friction={_FOOT_REGEX: (1.0, 5e-3, 5e-4)},
)

GO2_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        GO2_HIP_ACTUATOR_CFG,
        GO2_THIGH_CALF_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)

GO2_ACTION_SCALE = 0.25


def get_go2_robot_cfg() -> EntityCfg:
    """Return a fresh Unitree Go2 EntityCfg."""
    return EntityCfg(
        init_state=GO2_INIT_STATE,
        collisions=(GO2_FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=GO2_ARTICULATION,
    )
