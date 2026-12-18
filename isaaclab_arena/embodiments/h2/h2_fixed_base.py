# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Locked-root Unitree H2 Plus + Sharpa 22-DoF embodiments for tabletop bimanual manipulation."""

from __future__ import annotations

import os
from dataclasses import MISSING
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.controllers.pink_ik import (
    DampingTaskCfg,
    LocalFrameTaskCfg,
    NullSpacePostureTaskCfg,
    PinkIKControllerCfg,
)
from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.envs.mdp.actions.pink_actions_cfg import PinkInverseKinematicsActionCfg
from isaaclab.managers import (
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    SceneEntityCfg,
)
from isaaclab.sensors import CameraCfg
from isaaclab.utils.configclass import configclass
from isaaclab_teleop import XrCfg
from isaaclab_teleop.xr_cfg import XrAnchorRotationMode

import isaaclab_arena.terms.transforms as transforms_terms
from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.terms.events import reset_all_articulation_joints
from isaaclab_arena.utils.cameras import ArenaCameraCfg
from isaaclab_arena.utils.pose import Pose

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

# Default cached asset paths from Stage 1 (can be overridden via env vars)
DEFAULT_H2_ARENA_USD = str(
    Path.home()
    / ".cache/e2e-reference-app/h2plus/arena/"
    "cad338af883e420613a505da8e990d33d25699821554916a424ed24478a6f858/"
    "recipe-3/2fa2f8219b23ebcb21bf72f487a9341e8d4e77512bd7c8b520380852b08c88da/"
    "unitree_h2_arena.usdc"
)
DEFAULT_H2_PINK_URDF = str(
    Path.home()
    / ".cache/e2e-reference-app/h2plus/pink/"
    "cad338af883e420613a505da8e990d33d25699821554916a424ed24478a6f858/"
    "recipe-2/fc691fe6fbd4d3b0bc6fd96c118436e930087f42884f19f531ac13f6065f1bf0/"
    "unitree_h2.urdf"
)

H2_WAIST_JOINT_NAMES: list[str] = [
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
]

H2_ARM_JOINT_NAMES: list[str] = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

H2_LEFT_HAND_JOINT_NAMES: list[str] = [
    "left_thumb_CMC_FE",
    "left_thumb_CMC_AA",
    "left_thumb_MCP_FE",
    "left_thumb_MCP_AA",
    "left_thumb_IP",
    "left_index_MCP_FE",
    "left_index_MCP_AA",
    "left_index_PIP",
    "left_index_DIP",
    "left_middle_MCP_FE",
    "left_middle_MCP_AA",
    "left_middle_PIP",
    "left_middle_DIP",
    "left_ring_MCP_FE",
    "left_ring_MCP_AA",
    "left_ring_PIP",
    "left_ring_DIP",
    "left_pinky_CMC",
    "left_pinky_MCP_FE",
    "left_pinky_MCP_AA",
    "left_pinky_PIP",
    "left_pinky_DIP",
]

H2_RIGHT_HAND_JOINT_NAMES: list[str] = [
    "right_thumb_CMC_FE",
    "right_thumb_CMC_AA",
    "right_thumb_MCP_FE",
    "right_thumb_MCP_AA",
    "right_thumb_IP",
    "right_index_MCP_FE",
    "right_index_MCP_AA",
    "right_index_PIP",
    "right_index_DIP",
    "right_middle_MCP_FE",
    "right_middle_MCP_AA",
    "right_middle_PIP",
    "right_middle_DIP",
    "right_ring_MCP_FE",
    "right_ring_MCP_AA",
    "right_ring_PIP",
    "right_ring_DIP",
    "right_pinky_CMC",
    "right_pinky_MCP_FE",
    "right_pinky_MCP_AA",
    "right_pinky_PIP",
    "right_pinky_DIP",
]

# Exact live articulation order of the 44 Sharpa hand joints (from official configs/robots/h2_pink.yaml).
# IMPORTANT: PinkInverseKinematicsAction calls find_joints() with preserve_order=False, which always
# returns joints in this interleaved live USD order. Keeping H2_HAND_JOINT_NAMES in live order
# guarantees 1:1 alignment across Pink IK, teleop TensorReorderer, and GR00T N1.7 modality_config.
H2_HAND_JOINT_NAMES: list[str] = [
    "left_thumb_CMC_FE",
    "left_index_MCP_FE",
    "left_middle_MCP_FE",
    "left_ring_MCP_FE",
    "left_pinky_CMC",
    "right_thumb_CMC_FE",
    "right_index_MCP_FE",
    "right_middle_MCP_FE",
    "right_ring_MCP_FE",
    "right_pinky_CMC",
    "left_thumb_CMC_AA",
    "left_index_MCP_AA",
    "left_middle_MCP_AA",
    "left_ring_MCP_AA",
    "left_pinky_MCP_FE",
    "right_thumb_CMC_AA",
    "right_index_MCP_AA",
    "right_middle_MCP_AA",
    "right_ring_MCP_AA",
    "right_pinky_MCP_FE",
    "left_thumb_MCP_FE",
    "left_index_PIP",
    "left_middle_PIP",
    "left_ring_PIP",
    "left_pinky_MCP_AA",
    "right_thumb_MCP_FE",
    "right_index_PIP",
    "right_middle_PIP",
    "right_ring_PIP",
    "right_pinky_MCP_AA",
    "left_thumb_MCP_AA",
    "left_index_DIP",
    "left_middle_DIP",
    "left_ring_DIP",
    "left_pinky_PIP",
    "right_thumb_MCP_AA",
    "right_index_DIP",
    "right_middle_DIP",
    "right_ring_DIP",
    "right_pinky_PIP",
    "left_thumb_IP",
    "left_pinky_DIP",
    "right_thumb_IP",
    "right_pinky_DIP",
]
# Keep waist_roll_joint locked upright at 0.0 so the torso / ego_head horizon never rolls sideways,
# while unlocking waist_yaw_joint + waist_pitch_joint in Pink IK for natural turn + forward-lean reach.
H2_PINK_WAIST_JOINT_NAMES: list[str] = [
    "waist_yaw_joint",
    "waist_pitch_joint",
]
H2_PINK_CONTROLLED_JOINT_NAMES: list[str] = H2_PINK_WAIST_JOINT_NAMES + H2_ARM_JOINT_NAMES
H2_UPPER_BODY_JOINT_NAMES: list[str] = H2_WAIST_JOINT_NAMES + H2_ARM_JOINT_NAMES + H2_HAND_JOINT_NAMES

# STL-mesh-calibrated zero-interpenetration C-shape opposing pinch:
# - 4 fingers (index/middle/ring/pinky) are snugly adducted together (+0.53..+1.16 mm positive surface
#   clearance across Trigger 0..1, 0.0 mm mesh overlap) to narrow fingertip span to ~66.6..67.2 mm
#   (MP+DP span ~72.6 mm), sliding cleanly through the 80.0 mm fixture side cutout slots.
# - OPEN_C (Trigger=0): thumb pre-aligned in the palm-normal C-plane with 132.7 mm wide C-opening.
# - CLOSED_C (Trigger=1): thumb closes along a rounded C-arc so its fingertip elastomer pad opposes
#   the index/middle fingertip elastomer pad midpoint face-to-face (+1.2 mm unloaded clearance,
#   >=30 mm thumb-to-palm clearance, >=13 mm thumb-to-finger-MP clearance, zero interpenetration).
# All 13 regexes are mutually non-overlapping and cover all 44 Sharpa hand joints.
SHARPA_OPEN_C_RULES: list[tuple[str, float]] = [
    (r".*_thumb_CMC_FE", 1.24),
    (r".*_thumb_CMC_AA", -0.20),
    (r".*_thumb_MCP_FE", -0.32),
    (r".*_thumb_MCP_AA", -0.10),
    (r".*_thumb_IP", 0.08),
    (r".*_(index|middle|ring|pinky)_MCP_FE", 0.16),
    (r".*_index_MCP_AA", 0.056),
    (r".*_middle_MCP_AA", 0.018),
    (r".*_ring_MCP_AA", -0.022),
    (r".*_pinky_MCP_AA", -0.064),
    (r".*_(index|middle|ring|pinky)_PIP", 0.18),
    (r".*_(index|middle|ring|pinky)_DIP", 0.08),
    (r".*_pinky_CMC", 0.00),
]

SHARPA_CLOSED_C_RULES: list[tuple[str, float]] = [
    (r".*_thumb_CMC_FE", 1.47),
    (r".*_thumb_CMC_AA", 0.25),
    (r".*_thumb_MCP_FE", -0.22),
    (r".*_thumb_MCP_AA", -0.21),
    (r".*_thumb_IP", 0.10),
    (r".*_(index|middle|ring|pinky)_MCP_FE", 0.88),
    (r".*_index_MCP_AA", 0.056),
    (r".*_middle_MCP_AA", 0.018),
    (r".*_ring_MCP_AA", -0.022),
    (r".*_pinky_MCP_AA", -0.064),
    (r".*_(index|middle|ring|pinky)_PIP", 0.54),
    (r".*_(index|middle|ring|pinky)_DIP", 0.12),
    (r".*_pinky_CMC", 0.00),
]

# Ready tabletop manipulation joint pose: upright standing, chest-tucked forearms well behind & above
# the fixture/LCD (+10.6 cm X clearance, +7 cm Z clearance) + open zero-interference C-shape hands.
H2_READY_JOINT_POS: dict[str, float] = {
    ".*_hip_.*": 0.0,
    ".*_knee_.*": 0.0,
    ".*_ankle_.*": 0.0,
    "waist_.*": 0.0,
    "head_.*": 0.0,
    ".*_wrist_.*": 0.0,
    **dict(SHARPA_OPEN_C_RULES),
    "left_shoulder_pitch_joint": 0.55,
    "left_shoulder_roll_joint": 0.25,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": -0.60,
    "right_shoulder_pitch_joint": 0.55,
    "right_shoulder_roll_joint": -0.25,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": -0.60,
}


def resolve_h2_arena_usd() -> str:
    return os.environ.get("E2E_H2_ARENA_USD", DEFAULT_H2_ARENA_USD)


def resolve_h2_pink_urdf() -> str:
    return os.environ.get("E2E_H2_PINK_URDF", DEFAULT_H2_PINK_URDF)


def lock_h2_pelvis_prestartup(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
) -> None:
    """Attach an in-memory UsdPhysics.FixedJoint to each env's H2 pelvis.

    Preserves the asset-authored PhysicsArticulationRootAPI on ``Geometry/pelvis``
    without creating a duplicate articulation root or modifying USD files on disk.
    """
    del env_ids
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = env.sim.stage
    xform_cache = UsdGeom.XformCache()

    for env_prim_path in env.scene.env_prim_paths:
        pelvis_path = f"{env_prim_path}/Robot/Geometry/pelvis"
        pelvis_prim = stage.GetPrimAtPath(pelvis_path)
        if not pelvis_prim.IsValid():
            raise RuntimeError(f"Expected H2 pelvis prim at '{pelvis_path}' to lock root link.")
        joint_path = f"{env_prim_path}/Robot/pelvis_fixed_joint"
        if stage.GetPrimAtPath(joint_path).IsValid():
            continue

        world_tf = xform_cache.GetLocalToWorldTransform(pelvis_prim)
        pos = world_tf.ExtractTranslation()
        rot = world_tf.ExtractRotationQuat()
        imag = rot.GetImaginary()

        fixed_joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
        fixed_joint.CreateBody1Rel().SetTargets([pelvis_path])
        fixed_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(pos[0]), float(pos[1]), float(pos[2])))
        fixed_joint.CreateLocalRot0Attr().Set(
            Gf.Quatf(float(rot.GetReal()), float(imag[0]), float(imag[1]), float(imag[2]))
        )
        fixed_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))


_BODY_INDEX_CACHE: dict[tuple[int, str], int] = {}


def _get_cached_body_idx(robot, link_name: str) -> int:
    """Resolve and cache a single body index on an Articulation without per-step regex search."""
    key = (id(robot), link_name)
    idx = _BODY_INDEX_CACHE.get(key)
    if idx is not None and idx < len(robot.body_names) and robot.body_names[idx] == link_name:
        return idx
    body_ids, _ = robot.find_bodies(link_name)
    if not body_ids:
        raise ValueError(f"Body '{link_name}' not found in articulation.")
    idx = int(body_ids[0])
    _BODY_INDEX_CACHE[key] = idx
    return idx


def _relative_pose_xyzw(
    ref_pos: torch.Tensor,
    ref_quat: torch.Tensor,
    tgt_pos: torch.Tensor,
    tgt_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact (pos, quat_xyzw) of tgt frame in ref frame using pure quaternion math (NaN-free)."""
    # Normalize reference quaternion defensively and take conjugate q_ref^{-1} = (-x, -y, -z, w)
    rn = torch.linalg.norm(ref_quat, dim=-1, keepdim=True).clamp_min(1e-8)
    rq = ref_quat / rn
    rx, ry, rz, rw = -rq[:, 0], -rq[:, 1], -rq[:, 2], rq[:, 3]

    # Relative translation: rotate (tgt_pos - ref_pos) by q_ref^{-1}
    d = tgt_pos - ref_pos
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    tx = 2.0 * (ry * dz - rz * dy)
    ty = 2.0 * (rz * dx - rx * dz)
    tz = 2.0 * (rx * dy - ry * dx)
    rel_pos = torch.stack(
        [
            dx + rw * tx + (ry * tz - rz * ty),
            dy + rw * ty + (rz * tx - rx * tz),
            dz + rw * tz + (rx * ty - ry * tx),
        ],
        dim=-1,
    )

    # Relative orientation: q_rel = q_ref^{-1} * q_tgt (XYZW)
    tn = torch.linalg.norm(tgt_quat, dim=-1, keepdim=True).clamp_min(1e-8)
    tq = tgt_quat / tn
    ex, ey, ez, ew = tq[:, 0], tq[:, 1], tq[:, 2], tq[:, 3]
    qx = rw * ex + rx * ew + ry * ez - rz * ey
    qy = rw * ey - rx * ez + ry * ew + rz * ex
    qz = rw * ez + rx * ey - ry * ex + rz * ew
    qw = rw * ew - rx * ex - ry * ey - rz * ez
    rel_quat = torch.stack([qx, qy, qz, qw], dim=-1)
    rel_quat = rel_quat / torch.linalg.norm(rel_quat, dim=-1, keepdim=True).clamp_min(1e-8)
    return rel_pos, rel_quat


def get_link_pose_w(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    link_name: str,
) -> torch.Tensor:
    """Return link world pose [x, y, z, qx, qy, qz, qw] (7-D, XYZW)."""
    robot = env.scene[asset_cfg.name]
    body_idx = _get_cached_body_idx(robot, link_name)
    pos = robot.data.body_link_pos_w[:, body_idx, :]
    quat = robot.data.body_link_quat_w[:, body_idx, :]
    return torch.cat([pos, quat], dim=-1)


def get_eef_pos_pelvis_frame(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    target_link_name: str,
) -> torch.Tensor:
    """Return 3-D end-effector position in pelvis frame (fast, NaN-free quaternion algebra)."""
    robot = env.scene[asset_cfg.name]
    p_idx = _get_cached_body_idx(robot, "pelvis")
    t_idx = _get_cached_body_idx(robot, target_link_name)
    rel_pos, _ = _relative_pose_xyzw(
        robot.data.body_link_pos_w[:, p_idx, :],
        robot.data.body_link_quat_w[:, p_idx, :],
        robot.data.body_link_pos_w[:, t_idx, :],
        robot.data.body_link_quat_w[:, t_idx, :],
    )
    return rel_pos


def get_eef_quat_pelvis_frame(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    target_link_name: str,
) -> torch.Tensor:
    """Return 4-D end-effector quaternion (XYZW) in pelvis frame (fast, NaN-free quaternion algebra)."""
    robot = env.scene[asset_cfg.name]
    p_idx = _get_cached_body_idx(robot, "pelvis")
    t_idx = _get_cached_body_idx(robot, target_link_name)
    _, rel_quat = _relative_pose_xyzw(
        robot.data.body_link_pos_w[:, p_idx, :],
        robot.data.body_link_quat_w[:, p_idx, :],
        robot.data.body_link_pos_w[:, t_idx, :],
        robot.data.body_link_quat_w[:, t_idx, :],
    )
    return rel_quat


def _spawn_h2_robot_usd(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation=None,
    orientation=None,
    **kwargs,
):
    """Spawn unitree_h2_arena.usdc unmodified from disk, deactivating legacy Sharpa MjcActuator prims in-memory.

    Those 44 embedded Sharpa ``MjcActuator`` prims are redundant with Isaac Lab's ``ImplicitActuatorCfg``
    actuators and trigger a DOF-index mismatch in Newton's ``SolverMuJoCo`` that copies finger
    ``ctrlrange`` limits onto the waist, left shoulder, left elbow, left wrist, and left index joints.
    """
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    from pxr import Usd

    to_deactivate = [child for child in Usd.PrimRange(prim) if child.GetTypeName() == "MjcActuator"]
    for child in to_deactivate:
        child.SetActive(False)
    return prim


def make_h2_fixed_articulation_cfg() -> ArticulationCfg:
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            func=_spawn_h2_robot_usd,
            usd_path=resolve_h2_arena_usd(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            fix_root_link=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(-0.10, 0.0, 1.055),
            rot=(0.0, 0.0, 0.0, 1.0),
            joint_pos=dict(H2_READY_JOINT_POS),
            joint_vel={".*": 0.0},
        ),
        actuators={
            "legs_and_waist_roll": ImplicitActuatorCfg(
                joint_names_expr=[".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "waist_roll_joint"],
                stiffness=2000.0,
                damping=80.0,
            ),
            "waist": ImplicitActuatorCfg(
                joint_names_expr=["waist_yaw_joint", "waist_pitch_joint"],
                stiffness=2500.0,
                damping=120.0,
            ),
            "arms": ImplicitActuatorCfg(
                joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*"],
                stiffness=1500.0,
                damping=60.0,
                effort_limit_sim=80.0,
            ),
            "wrists": ImplicitActuatorCfg(
                joint_names_expr=[".*_wrist_.*"],
                stiffness=300.0,
                damping=12.0,
                effort_limit_sim=25.0,
            ),
            "head": ImplicitActuatorCfg(
                joint_names_expr=["head_.*"],
                stiffness=50.0,
                damping=2.0,
            ),
            "sharpa_hands": ImplicitActuatorCfg(
                joint_names_expr=["(left|right)_(thumb|index|middle|ring|pinky)_.*"],
                stiffness=40.0,
                damping=2.0,
                velocity_limit_sim=8.0,
                effort_limit_sim=2.5,
            ),
        },
    )


def configure_h2_newton_contacts(env_cfg) -> None:
    """Tune Newton/MuJoCo-Warp pre-build contact settings for thin 3.8 mm LCD panel manipulation.

    No-op when ``env_cfg.sim.physics`` is PhysX.
    """
    physics = getattr(getattr(env_cfg, "sim", None), "physics", None)
    if physics is None or not hasattr(physics, "default_shape_cfg"):
        return
    physics.num_substeps = 4
    physics.default_shape_cfg.gap = 0.0
    physics.default_shape_cfg.margin = 0.0


def apply_h2_newton_contact_tuning() -> bool:
    """Apply stiff, zero-deadband contact parameters to the active Newton/MuJoCo-Warp GPU model.

    Fixes three USD->MuJoCo contact issues in-memory (without modifying disk USDs):
    1. Clears USD-inherited ``geom_gap=0.002`` (2 mm zero-force deadband mapped from PhysX contactOffset).
    2. Stiffens ``geom_solref`` from soft ``[0.02..0.06, 0.9]`` to crisp ``[0.006, 1.0]`` with
       ``geom_solimp=[0.95, 0.99, 0.001]`` so fingers do not sink into the 3.8 mm LCD or fixture.
    3. Floors zero-friction leg geoms to ``>= 0.5`` to avoid MuJoCo-Warp ``MJ_MINMU`` NaN warnings.
    """
    try:
        import numpy as np
        import warp as wp
        from isaaclab_newton.physics import NewtonManager
    except Exception:
        return False

    solver = getattr(NewtonManager, "_solver", None)
    mwm = getattr(solver, "mjw_model", None)
    if mwm is None:
        return False

    nmodel = NewtonManager.get_model()
    mwm.geom_gap.assign(
        wp.array(np.zeros_like(mwm.geom_gap.numpy()), dtype=mwm.geom_gap.dtype, device=mwm.geom_gap.device)
    )
    mwm.geom_margin.assign(
        wp.array(np.zeros_like(mwm.geom_margin.numpy()), dtype=mwm.geom_margin.dtype, device=mwm.geom_margin.device)
    )
    if hasattr(nmodel, "shape_gap") and nmodel.shape_gap is not None:
        nmodel.shape_gap.assign(
            wp.array(np.zeros_like(nmodel.shape_gap.numpy()), dtype=nmodel.shape_gap.dtype, device=nmodel.shape_gap.device)
        )

    solref_np = mwm.geom_solref.numpy().copy()
    solref_np[..., 0] = 0.006
    solref_np[..., 1] = 1.0
    mwm.geom_solref.assign(wp.array(solref_np, dtype=mwm.geom_solref.dtype, device=mwm.geom_solref.device))

    solimp_np = mwm.geom_solimp.numpy().copy()
    solimp_np[..., 0] = 0.95
    solimp_np[..., 1] = 0.99
    solimp_np[..., 2] = 0.001
    mwm.geom_solimp.assign(wp.array(solimp_np, dtype=mwm.geom_solimp.dtype, device=mwm.geom_solimp.device))

    fric_np = mwm.geom_friction.numpy().copy()
    fric_np[..., 0] = np.maximum(fric_np[..., 0], 0.5)
    mwm.geom_friction.assign(wp.array(fric_np, dtype=mwm.geom_friction.dtype, device=mwm.geom_friction.device))
    return True


@configclass
class H2FixedSceneCfg:
    """Locked-root Unitree H2 Plus + Sharpa 22-DoF scene config."""

    robot: ArticulationCfg = make_h2_fixed_articulation_cfg()


@configclass
class H2ThreeCameraCfg(ArenaCameraCfg):
    """Standard 3-camera egocentric suite (16:9): ego_head + left_wrist + right_wrist."""

    ego_head: CameraCfg = CameraCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Geometry/pelvis/waist_yaw_link/waist_roll_link/"
            "torso_link/head_pitch_link/head_yaw_link/EgoHeadCam"
        ),
        update_period=0.0,
        height=360,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, clipping_range=(0.08, 10.0)),
        offset=CameraCfg.OffsetCfg(
            pos=(0.10, 0.0, 0.08),
            # Pitch downward ~50 deg so tucked hands, closer 15-deg tray, and closer fixture/LCD stay framed
            rot=(0.0, 0.42262, 0.0, 0.90631),
            convention="world",
        ),
    )

    left_wrist: CameraCfg = CameraCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Geometry/pelvis/waist_yaw_link/waist_roll_link/"
            "torso_link/left_shoulder_pitch_link/left_shoulder_roll_link/"
            "left_shoulder_yaw_link/left_elbow_link/left_wrist_roll_link/"
            "left_wrist_pitch_link/left_wrist_yaw_link/LeftWristCam"
        ),
        update_period=0.0,
        height=360,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, clipping_range=(0.03, 5.0)),
        offset=CameraCfg.OffsetCfg(
            # Mounted on inner palm-side of wrist (-Y) clear of thumb (+Z), looking forward at fingertips
            pos=(0.04, -0.065, 0.0),
            rot=(0.0, 0.0, 0.08716, 0.99619),
            convention="world",
        ),
    )

    right_wrist: CameraCfg = CameraCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Geometry/pelvis/waist_yaw_link/waist_roll_link/"
            "torso_link/right_shoulder_pitch_link/right_shoulder_roll_link/"
            "right_shoulder_yaw_link/right_elbow_link/right_wrist_roll_link/"
            "right_wrist_pitch_link/right_wrist_yaw_link/RightWristCam"
        ),
        update_period=0.0,
        height=360,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, clipping_range=(0.03, 5.0)),
        offset=CameraCfg.OffsetCfg(
            # Mounted on inner palm-side of wrist (+Y) clear of thumb (+Z), looking forward at fingertips
            pos=(0.04, 0.065, 0.0),
            rot=(0.0, 0.0, -0.08716, 0.99619),
            convention="world",
        ),
    )


@configclass
class H2FixedObservationsCfg:
    """Observations aligned with GR00T N1.7 / GR00T 2 / openpi / OpenWAM contracts."""

    @configclass
    class PolicyCfg(ObsGroup):
        actions = ObsTerm(func=base_mdp.last_action)
        robot_joint_pos = ObsTerm(func=base_mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        robot_joint_vel = ObsTerm(func=base_mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        upper_body_joint_pos = ObsTerm(
            func=base_mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=H2_UPPER_BODY_JOINT_NAMES, preserve_order=True)},
        )
        left_eef_pos = ObsTerm(
            func=get_eef_pos_pelvis_frame,
            params={"asset_cfg": SceneEntityCfg("robot"), "target_link_name": "left_hand_flange"},
        )
        left_eef_quat = ObsTerm(
            func=get_eef_quat_pelvis_frame,
            params={"asset_cfg": SceneEntityCfg("robot"), "target_link_name": "left_hand_flange"},
        )
        right_eef_pos = ObsTerm(
            func=get_eef_pos_pelvis_frame,
            params={"asset_cfg": SceneEntityCfg("robot"), "target_link_name": "right_hand_flange"},
        )
        right_eef_quat = ObsTerm(
            func=get_eef_quat_pelvis_frame,
            params={"asset_cfg": SceneEntityCfg("robot"), "target_link_name": "right_hand_flange"},
        )
        head_cam_pose_w = ObsTerm(
            func=get_link_pose_w,
            params={"asset_cfg": SceneEntityCfg("robot"), "link_name": "head_yaw_link"},
        )
        left_flange_pose_w = ObsTerm(
            func=get_link_pose_w,
            params={"asset_cfg": SceneEntityCfg("robot"), "link_name": "left_hand_flange"},
        )
        right_flange_pose_w = ObsTerm(
            func=get_link_pose_w,
            params={"asset_cfg": SceneEntityCfg("robot"), "link_name": "right_hand_flange"},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class H2FixedEventCfg:
    """Standard articulation reset (root lock is handled natively via UsdFileCfg.fix_root_link=True)."""

    reset_all = EventTerm(func=reset_all_articulation_joints, mode="reset")


@configclass
class H2FixedJointActionCfg:
    """61-D upper-body joint position control (3 waist + 14 arm + 44 Sharpa hand joints)."""

    upper_body_joint_pos = JointPositionActionCfg(
        asset_name="robot",
        joint_names=H2_UPPER_BODY_JOINT_NAMES,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )


def make_h2_pink_action_cfg() -> PinkInverseKinematicsActionCfg:
    urdf_path = resolve_h2_pink_urdf()
    return PinkInverseKinematicsActionCfg(
        asset_name="robot",
        pink_controlled_joint_names=list(H2_PINK_CONTROLLED_JOINT_NAMES),
        hand_joint_names=list(H2_HAND_JOINT_NAMES),
        target_eef_link_names={
            "left_wrist": "left_hand_flange",
            "right_wrist": "right_hand_flange",
        },
        enable_gravity_compensation=False,
        controller=PinkIKControllerCfg(
            articulation_name="robot",
            base_link_name="pelvis",
            num_hand_joints=len(H2_HAND_JOINT_NAMES),
            urdf_path=urdf_path,
            show_ik_warnings=False,
            fail_on_joint_limit_violation=False,
            variable_input_tasks=[
                LocalFrameTaskCfg(
                    frame="left_hand_flange",
                    base_link_frame_name="pelvis",
                    position_cost=12.0,
                    orientation_cost=2.0,
                    lm_damping=0.5,
                    gain=1.0,
                ),
                LocalFrameTaskCfg(
                    frame="right_hand_flange",
                    base_link_frame_name="pelvis",
                    position_cost=12.0,
                    orientation_cost=2.0,
                    lm_damping=0.5,
                    gain=1.0,
                ),
                NullSpacePostureTaskCfg(
                    cost=0.2,
                    gain=0.2,
                    lm_damping=0.0,
                    controlled_frames=["left_hand_flange", "right_hand_flange"],
                    controlled_joints=[
                        name for name in H2_ARM_JOINT_NAMES if "_shoulder_" in name or "_elbow_" in name
                    ],
                ),
                # Direct soft waist centering (controlled_frames=[] disables null-space projection)
                # so the waist stays naturally upright near home and leans/turns smoothly when extending reach.
                NullSpacePostureTaskCfg(
                    cost=0.6,
                    gain=0.25,
                    lm_damping=0.0,
                    controlled_frames=[],
                    controlled_joints=list(H2_PINK_WAIST_JOINT_NAMES),
                ),
            ],
            fixed_input_tasks=[DampingTaskCfg(cost=1e-3)],
        ),
    )


@configclass
class H2FixedPinkActionCfg:
    """58-D Pink IK action: left flange (7) + right flange (7) + 44 Sharpa hand joints."""

    upper_body_ik: PinkInverseKinematicsActionCfg = make_h2_pink_action_cfg()


class H2FixedBaseEmbodimentBase(EmbodimentBase):
    """Base locked-root Unitree H2 Plus + Sharpa 22-DoF embodiment."""

    default_arm_mode = ArmMode.DUAL_ARM

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
        concatenate_observation_terms: bool = False,
        arm_mode: ArmMode | None = None,
    ):
        super().__init__(enable_cameras, initial_pose, concatenate_observation_terms, arm_mode)
        self.scene_config = H2FixedSceneCfg()
        self.observation_config = H2FixedObservationsCfg()
        self.observation_config.policy.concatenate_terms = self.concatenate_observation_terms
        self.event_config = H2FixedEventCfg()
        self.camera_config = H2ThreeCameraCfg()
        self.action_config = MISSING

        # First-person XR anchor relative to H2 standing pelvis (z=1.055, facing +X).
        # - anchor_pos=(0, 0, -1.055) places VR floor at world z=0.0 so operator eyes match H2 head height.
        # - anchor_rot=(0, 0, -0.70711, 0.70711) (-90 deg Z, same as Arena GR1T2/G1) aligns OpenXR +Y forward with H2 +X.
        self.xr: XrCfg = XrCfg(
            anchor_pos=(0.0, 0.0, -1.055),
            anchor_rot=(0.0, 0.0, -0.70711, 0.70711),
            anchor_prim_path="/World/envs/env_0/Robot/Geometry/pelvis",
            anchor_rotation_mode=XrAnchorRotationMode.FOLLOW_PRIM_SMOOTHED,
            fixed_anchor_height=True,
        )

    def get_teleop_target_frame_prim_path(self) -> str | None:
        # Keep controller poses in world/env frame so they match PinkInverseKinematicsAction directly
        return None


@register_asset
class H2FixedBaseJointEmbodiment(H2FixedBaseEmbodimentBase):
    """Locked-root H2 Plus + Sharpa 22-DoF with direct 58-D joint position actions."""

    registry_name = "h2_fixed_joint"
    tags = ["embodiment"]

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
    ):
        super().__init__(enable_cameras=enable_cameras, initial_pose=initial_pose)
        self.action_config = H2FixedJointActionCfg()


@register_asset
class H2FixedBasePinkEmbodiment(H2FixedBaseEmbodimentBase):
    """Locked-root H2 Plus + Sharpa 22-DoF with Pink IK EEF + 44-D Sharpa hand actions."""

    registry_name = "h2_fixed_pink"
    tags = ["embodiment"]

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
    ):
        super().__init__(enable_cameras=enable_cameras, initial_pose=initial_pose)
        self.action_config = H2FixedPinkActionCfg()
