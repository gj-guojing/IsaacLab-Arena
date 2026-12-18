# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Unmodified LCD workstation USD assets loaded directly from interactive_specs.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_arena.assets.background import Background
from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.utils.pose import Pose

DEFAULT_LCD_ASSETS_DIR = Path("/home/guojing/GitRepo/lcd_panel_inspection_sim/assets")
# Ergonomic bimanual workstation placement pulled close to the table front edge (x_min = 0.1556):
# - Tray at (0.37, 0.29) angled 15 deg inward relative to table long edge (Y), front corner at x ~ 0.170.
# - Fixture at (0.47, -0.23) (5 cm further from the robot than 0.42) with ample clearance from the Tray.
DEFAULT_LCD_TRAY_POS_XY: tuple[float, float] = (0.37, 0.29)
DEFAULT_LCD_TRAY_YAW_DEG: float = -75.0
DEFAULT_LCD_FIXTURE_POS_XY: tuple[float, float] = (0.47, -0.23)


def compute_lcd_tray_pose(specs: dict) -> tuple[tuple[float, float, float], float, tuple[float, float, float, float]]:
    """Return (position_xyz, yaw_deg, quat_xyzw) for the ergonomically angled pink foam tray."""
    z_table = float(specs["table"]["z_table"])
    pos = (DEFAULT_LCD_TRAY_POS_XY[0], DEFAULT_LCD_TRAY_POS_XY[1], z_table)
    yaw_deg = float(DEFAULT_LCD_TRAY_YAW_DEG)
    quat_xyzw = tuple(float(v) for v in Rotation.from_euler("z", yaw_deg, degrees=True).as_quat())
    return pos, yaw_deg, quat_xyzw


def compute_lcd_fixture_pose(specs: dict) -> tuple[float, float, float]:
    """Return world (x, y, z) for the tilted LCD fixture pulled closer to the operator."""
    z_table = float(specs["fixture"]["world_pose"]["position"][2])
    return (DEFAULT_LCD_FIXTURE_POS_XY[0], DEFAULT_LCD_FIXTURE_POS_XY[1], z_table)


def resolve_lcd_assets_dir() -> Path:
    return Path(os.environ.get("LCD_ASSETS_DIR", str(DEFAULT_LCD_ASSETS_DIR))).expanduser()


def load_lcd_specs() -> dict:
    return json.loads((resolve_lcd_assets_dir() / "interactive_specs.json").read_text())


def wxyz_to_xyzw(q: list[float]) -> tuple[float, float, float, float]:
    return (float(q[1]), float(q[2]), float(q[3]), float(q[0]))


def compute_product_on_fixture_pose(
    specs: dict,
    fixture_pos_xyz: tuple[float, float, float] | None = None,
    fixture_yaw_deg: float = 0.0,
) -> Pose:
    """Compute world Pose (XYZW) of the thin LCD panel resting on the (optionally shifted/rotated) fixture."""
    fix_pos = np.array(
        fixture_pos_xyz if fixture_pos_xyz is not None else compute_lcd_fixture_pose(specs),
        dtype=np.float64,
    )
    rotor_in_base = np.array(specs["fixture"]["rotor_joint"]["local_pos_in_base"], dtype=np.float64)
    prod_in_rotor = np.array(
        specs["fixture"]["product_resting_on_fixture_local"]["center_in_rotor"], dtype=np.float64
    )
    r_prod_in_rotor = np.array(
        specs["fixture"]["product_resting_on_fixture_local"]["R_prod_in_rotor"], dtype=np.float64
    )
    rot_fix = Rotation.from_euler("z", float(fixture_yaw_deg), degrees=True)
    world_pos = fix_pos + rot_fix.apply(rotor_in_base + prod_in_rotor)
    quat_xyzw = (rot_fix * Rotation.from_matrix(r_prod_in_rotor)).as_quat()
    return Pose(
        position_xyz=tuple(float(v) for v in world_pos),
        rotation_xyzw=tuple(float(v) for v in quat_xyzw),
    )


def make_factory_warehouse_background(specs: dict) -> Background:
    """Industrial factory / warehouse background (same Simple_Warehouse used by H2 E2E)."""
    return Background(
        name="factory_warehouse",
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/warehouse.usd",
        initial_pose=Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)),
        object_min_z=float(specs["table"]["z_table"]) - 0.35,
        reset_nested_physics=False,
        ground_plane_z=None,
    )


def make_lcd_table_object(specs: dict) -> Object:
    assets_dir = resolve_lcd_assets_dir()
    table_pos = tuple(float(v) for v in specs["table"]["world_pose"]["position"])
    table_rot = wxyz_to_xyzw(specs["table"]["world_pose"]["quat_wxyz"])
    return Object(
        name="lcd_table",
        usd_path=str(assets_dir / "table.usd"),
        object_type=ObjectType.BASE,
        initial_pose=Pose(position_xyz=table_pos, rotation_xyzw=table_rot),
    )


def _spawn_lcd_tray_usd(prim_path: str, cfg: sim_utils.UsdFileCfg, translation=None, orientation=None, **kwargs):
    """Spawn tray.usd unmodified from disk, applying kinematic RigidBodyAPI in-memory so randomized poses move colliders."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    from pxr import UsdPhysics

    rb = UsdPhysics.RigidBodyAPI.Apply(prim)
    rb.CreateKinematicEnabledAttr().Set(True)
    return prim


def make_lcd_tray_object(specs: dict) -> Object:
    assets_dir = resolve_lcd_assets_dir()
    tray_pos, _, tray_rot = compute_lcd_tray_pose(specs)
    obj = Object(
        name="lcd_tray",
        usd_path=str(assets_dir / "tray.usd"),
        object_type=ObjectType.RIGID,
        initial_pose=Pose(position_xyz=tray_pos, rotation_xyzw=tray_rot),
    )
    obj.object_cfg.spawn.func = _spawn_lcd_tray_usd
    obj.object_cfg.spawn.activate_contact_sensors = False
    obj.object_cfg.spawn.rigid_props = None
    return obj


def _spawn_lcd_fixture_usd(prim_path: str, cfg: sim_utils.UsdFileCfg, translation=None, orientation=None, **kwargs):
    """Spawn fixture.usd unmodified from disk, widening degenerate lower==upper joint limits in-memory for MuJoCo/Newton."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    from pxr import Usd, UsdPhysics

    for child in Usd.PrimRange(prim):
        if child.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(child)
            lo = j.GetLowerLimitAttr().Get()
            hi = j.GetUpperLimitAttr().Get()
            if lo is not None and hi is not None and float(lo) >= float(hi):
                mid = 0.5 * (float(lo) + float(hi))
                j.GetLowerLimitAttr().Set(mid - 0.05)
                j.GetUpperLimitAttr().Set(mid + 0.05)
    return prim


def make_lcd_fixture_object(specs: dict) -> Object:
    assets_dir = resolve_lcd_assets_dir()
    fixture_pos = compute_lcd_fixture_pose(specs)
    obj = Object(
        name="lcd_fixture",
        usd_path=str(assets_dir / "fixture.usd"),
        object_type=ObjectType.ARTICULATION,
        initial_pose=Pose(position_xyz=fixture_pos, rotation_xyzw=(0.0, 0.0, 0.0, 1.0)),
    )
    obj.object_cfg.spawn.func = _spawn_lcd_fixture_usd
    obj.object_cfg.actuators = {
        "rotor": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=0.0,
            damping=4.0,
        ),
    }
    return obj


def make_lcd_product_object(specs: dict) -> Object:
    assets_dir = resolve_lcd_assets_dir()
    init_pose = compute_product_on_fixture_pose(specs)
    return Object(
        name="lcd_product",
        usd_path=str(assets_dir / "product.usd"),
        object_type=ObjectType.RIGID,
        initial_pose=init_pose,
    )
