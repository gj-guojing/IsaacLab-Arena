# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Four-stage physical verification task for thin LCD panel bimanual pick-and-place."""

from __future__ import annotations

from functools import partial

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from isaaclab_arena.assets.object import Object
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.object_peak_speed_exceeded import ObjectPeakSpeedExceededRateMetric
from isaaclab_arena.metrics.success_rate import SuccessRateMetric
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena_environments.lcd_panel.lcd_assets import (
    compute_lcd_tray_pose,
    compute_product_on_fixture_pose,
)


@configclass
class LcdSceneLightingCfg(InteractiveSceneCfg):
    """Subtle fill light complementing Simple_Warehouse's industrial ceiling lighting."""

    dome_light = AssetBaseCfg(
        prim_path="/World/LcdFillLight",
        spawn=sim_utils.DomeLightCfg(intensity=450.0, color=(0.95, 0.95, 0.98)),
    )


LCD_PANEL_HALF_EXTENTS_M: tuple[float, float, float] = (0.17535, 0.115, 0.0019)
_HAND_CLEARANCE_BODIES: tuple[str, ...] = (
    "left_thumb_DP",
    "left_index_DP",
    "left_middle_DP",
    "right_thumb_DP",
    "right_index_DP",
    "right_middle_DP",
)
_HAND_CLEARANCE_IDS_CACHE: dict[int, list[int]] = {}


def _get_hand_clearance_body_ids(robot) -> list[int]:
    """Resolve and cache fingertip (or fallback flange) body IDs once per robot instance."""
    key = id(robot)
    cached = _HAND_CLEARANCE_IDS_CACHE.get(key)
    if cached is not None:
        return cached
    tip_ids: list[int] = []
    for bname in _HAND_CLEARANCE_BODIES:
        ids, _ = robot.find_bodies(bname)
        if ids:
            tip_ids.append(int(ids[0]))
    if not tip_ids:
        l_ids, _ = robot.find_bodies("left_hand_flange")
        r_ids, _ = robot.find_bodies("right_hand_flange")
        tip_ids = [int(l_ids[0]), int(r_ids[0])]
    _HAND_CLEARANCE_IDS_CACHE[key] = tip_ids
    return tip_ids


def _point_to_oriented_box_distance(
    points_w: torch.Tensor,
    box_center_w: torch.Tensor,
    box_quat_xyzw: torch.Tensor,
    half_extents: tuple[float, float, float],
) -> torch.Tensor:
    """Exact Euclidean distance from points (N, M, 3) to an oriented 3D box (N, 3)/(N, 4 XYZW)."""
    qx = box_quat_xyzw[:, 0]
    qy = box_quat_xyzw[:, 1]
    qz = box_quat_xyzw[:, 2]
    qw = box_quat_xyzw[:, 3]
    # Rotation matrix columns (local axes expressed in world frame)
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qw * qz)
    r02 = 2.0 * (qx * qz + qw * qy)
    r10 = 2.0 * (qx * qy + qw * qz)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qw * qx)
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

    rel = points_w - box_center_w.unsqueeze(1)  # (N, M, 3)
    rx, ry, rz = rel[..., 0], rel[..., 1], rel[..., 2]
    # Project onto box local axes via R^T @ rel
    lx = rx * r00.unsqueeze(1) + ry * r10.unsqueeze(1) + rz * r20.unsqueeze(1)
    ly = rx * r01.unsqueeze(1) + ry * r11.unsqueeze(1) + rz * r21.unsqueeze(1)
    lz = rx * r02.unsqueeze(1) + ry * r12.unsqueeze(1) + rz * r22.unsqueeze(1)

    hx, hy, hz = half_extents
    dx = torch.clamp(torch.abs(lx) - hx, min=0.0)
    dy = torch.clamp(torch.abs(ly) - hy, min=0.0)
    dz = torch.clamp(torch.abs(lz) - hz, min=0.0)
    return torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-12)


def compute_lcd_subtask_metrics(
    env: ManagerBasedRLEnv,
    product_name: str = "lcd_product",
    robot_name: str = "robot",
    fixture_pos_xyz: tuple[float, float, float] | None = None,
    tray_pos_xyz: tuple[float, float, float] | None = None,
    tray_yaw_deg: float = -75.0,
    pocket_floor_z_local: float = 0.02,
    xy_tol_m: float = 0.035,
    z_tol_m: float = 0.014,
    max_tilt_deg: float = 12.0,
    max_yaw_err_deg: float = 15.0,
    max_speed_mps: float = 0.05,
    min_hand_panel_clearance_m: float = 0.04,
) -> dict[str, torch.Tensor]:
    """Compute detailed 4-stage physical verification metrics for LCD panel bimanual transfer."""
    product = env.scene[product_name]
    robot = env.scene[robot_name]
    pos_w = product.data.root_pos_w - env.scene.env_origins
    quat_xyzw = product.data.root_quat_w  # Isaac Lab 3.0 XYZW
    vel_w = product.data.root_lin_vel_w

    # Stage A: extracted from fixture
    if fixture_pos_xyz is not None:
        fx, fy, fz = fixture_pos_xyz
        dfx = pos_w[:, 0] - fx
        dfy = pos_w[:, 1] - fy
        dfz = pos_w[:, 2] - fz
        fix_dist = torch.sqrt(dfx * dfx + dfy * dfy + dfz * dfz + 1e-12)
        extracted = (fix_dist > 0.08) & (pos_w[:, 2] > fz + 0.03)
    else:
        fix_dist = torch.zeros(pos_w.shape[0], device=pos_w.device, dtype=pos_w.dtype)
        extracted = torch.zeros(pos_w.shape[0], device=pos_w.device, dtype=torch.bool)

    # Stages C & D: flat, aligned, settled inside Tray pocket with fingertips clear of the 3D panel box
    if tray_pos_xyz is None and "lcd_tray" in env.scene.rigid_objects:
        tray_obj = env.scene["lcd_tray"]
        t_pos = tray_obj.data.root_pos_w - env.scene.env_origins
        t_quat = tray_obj.data.root_quat_w  # XYZW
        tx, ty, tz = t_pos[:, 0], t_pos[:, 1], t_pos[:, 2]
        # Tray local X-axis in world XY plane from XYZW quaternion
        tqx, tqy, tqz, tqw = t_quat[:, 0], t_quat[:, 1], t_quat[:, 2], t_quat[:, 3]
        c_yaw = 1.0 - 2.0 * (tqy * tqy + tqz * tqz)
        s_yaw = 2.0 * (tqx * tqy + tqw * tqz)
        target_z = tz + pocket_floor_z_local + 0.0019
        dx_w = pos_w[:, 0] - tx
        dy_w = pos_w[:, 1] - ty
    else:
        if tray_pos_xyz is None:
            tray_pos_xyz = (0.37, 0.29, 1.018543)
        target_z = tray_pos_xyz[2] + pocket_floor_z_local + 0.0019
        yaw_rad = float(np.deg2rad(tray_yaw_deg))
        c_yaw = float(np.cos(yaw_rad))
        s_yaw = float(np.sin(yaw_rad))
        dx_w = pos_w[:, 0] - tray_pos_xyz[0]
        dy_w = pos_w[:, 1] - tray_pos_xyz[1]

    dx_local = torch.abs(c_yaw * dx_w + s_yaw * dy_w)
    dy_local = torch.abs(-s_yaw * dx_w + c_yaw * dy_w)
    dz = torch.abs(pos_w[:, 2] - target_z)
    in_pocket = (dx_local < xy_tol_m) & (dy_local < xy_tol_m) & (dz < z_tol_m)

    qx, qy, qz, qw = quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2], quat_xyzw[:, 3]
    nz = torch.clamp(torch.abs(1.0 - 2.0 * (qx * qx + qy * qy)), 0.0, 1.0)
    tilt_deg = torch.rad2deg(torch.acos(nz))
    is_flat = tilt_deg <= max_tilt_deg

    px_x = 1.0 - 2.0 * (qy * qy + qz * qz)
    px_y = 2.0 * (qx * qy + qw * qz)
    yaw_align = torch.clamp(torch.abs(px_x * c_yaw + px_y * s_yaw), 0.0, 1.0)
    yaw_err_deg = torch.rad2deg(torch.acos(yaw_align))
    is_aligned = yaw_err_deg <= max_yaw_err_deg

    speed = torch.linalg.norm(vel_w, dim=-1)
    is_settled = speed < max_speed_mps

    # Exact 3D distance from fingertip pads to the oriented 35.07 x 23.00 x 0.38 cm LCD panel box
    tip_ids = _get_hand_clearance_body_ids(robot)
    tips_w = robot.data.body_pos_w[:, tip_ids, :] - env.scene.env_origins.unsqueeze(1)
    tip_dists = _point_to_oriented_box_distance(tips_w, pos_w, quat_xyzw, LCD_PANEL_HALF_EXTENTS_M)
    min_hand_clearance = tip_dists.min(dim=-1).values

    hands_clear = min_hand_clearance > min_hand_panel_clearance_m
    placed_in_tray = in_pocket & is_flat & is_aligned & is_settled
    placed_and_clear = placed_in_tray & hands_clear

    return {
        "extracted": extracted,
        "in_pocket": in_pocket,
        "is_flat": is_flat,
        "is_aligned": is_aligned,
        "is_settled": is_settled,
        "hands_clear": hands_clear,
        "placed_in_tray": placed_in_tray,
        "placed_and_clear": placed_and_clear,
        "fix_dist_m": fix_dist,
        "tilt_deg": tilt_deg,
        "yaw_err_deg": yaw_err_deg,
        "speed_mps": speed,
        "min_hand_clearance_m": min_hand_clearance,
    }


def lcd_extracted_from_fixture(
    env: ManagerBasedRLEnv,
    product_cfg: SceneEntityCfg,
    fixture_pos_xyz: tuple[float, float, float],
    min_clearance_m: float = 0.08,
) -> torch.Tensor:
    """Stage A: LCD panel lifted/extracted away from the (possibly randomized) fixture resting pose."""
    product = env.scene[product_cfg.name]
    pos_w = product.data.root_pos_w - env.scene.env_origins
    if "lcd_fixture" in env.scene.articulations:
        fix_pos = env.scene["lcd_fixture"].data.root_pos_w - env.scene.env_origins
        ref_x = fix_pos[:, 0]
        ref_y = fix_pos[:, 1]
        ref_z = fix_pos[:, 2] + 0.2511  # resting panel center ~25.1 cm above fixture base
        dist = torch.sqrt((pos_w[:, 0] - ref_x) ** 2 + (pos_w[:, 1] - ref_y) ** 2 + (pos_w[:, 2] - ref_z) ** 2 + 1e-12)
        return (dist > min_clearance_m) & (pos_w[:, 2] > ref_z + 0.03)
    ref = torch.tensor(fixture_pos_xyz, device=pos_w.device, dtype=pos_w.dtype)
    dist = torch.linalg.norm(pos_w - ref, dim=-1)
    return (dist > min_clearance_m) & (pos_w[:, 2] > fixture_pos_xyz[2] + 0.03)


def lcd_placed_flat_and_clear_in_tray(
    env: ManagerBasedRLEnv,
    product_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
    tray_pos_xyz: tuple[float, float, float],
    tray_yaw_deg: float,
    pocket_floor_z_local: float,
    xy_tol_m: float = 0.035,
    z_tol_m: float = 0.014,
    max_tilt_deg: float = 12.0,
    max_yaw_err_deg: float = 15.0,
    max_speed_mps: float = 0.05,
    min_hand_clearance_m: float = 0.04,
) -> torch.Tensor:
    """Stages C & D: LCD panel rests flat, aligned, and settled inside live Tray pocket with fingertips >4 cm clear."""
    m = compute_lcd_subtask_metrics(
        env,
        product_name=product_cfg.name,
        robot_name=robot_cfg.name,
        tray_pos_xyz=None,  # always track live lcd_tray pose (supports randomized episodes!)
        tray_yaw_deg=tray_yaw_deg,
        pocket_floor_z_local=pocket_floor_z_local,
        xy_tol_m=xy_tol_m,
        z_tol_m=z_tol_m,
        max_tilt_deg=max_tilt_deg,
        max_yaw_err_deg=max_yaw_err_deg,
        max_speed_mps=max_speed_mps,
        min_hand_panel_clearance_m=min_hand_clearance_m,
    )
    return m["placed_and_clear"]


class LcdPickPlaceTask(TaskBase):
    """Bimanual thin LCD panel pick-from-fixture, rotate-90-deg, and place-in-tray task."""

    def __init__(
        self,
        product: Object,
        specs: dict,
        episode_length_s: float = 30.0,
    ):
        super().__init__(
            episode_length_s=episode_length_s,
            task_description=(
                "Pinch the thin LCD panel from the tilted fixture with both hands, "
                "extract it cleanly, rotate it 90 degrees, and place it flat into the left pink foam tray."
            ),
        )
        self.product = product
        self.specs = specs
        self.scene_config = LcdSceneLightingCfg(num_envs=1, env_spacing=4.0, replicate_physics=False)

        self._tray_pos, self._tray_yaw_deg, _ = compute_lcd_tray_pose(specs)
        self._pocket_floor_z = float(specs["tray"]["pocket_floor_z_local_m"])
        self._fixture_prod_pos = compute_product_on_fixture_pose(specs).position_xyz

    def get_scene_cfg(self):
        return self.scene_config

    def get_termination_cfg(self) -> TaskTerminationCfg:
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[
                CompletionCriteria(
                    name="lcd_bimanual_transfer",
                    predicate_sequence=[
                        partial(
                            lcd_extracted_from_fixture,
                            product_cfg=SceneEntityCfg(self.product.name),
                            fixture_pos_xyz=self._fixture_prod_pos,
                        ),
                        partial(
                            lcd_placed_flat_and_clear_in_tray,
                            product_cfg=SceneEntityCfg(self.product.name),
                            robot_cfg=SceneEntityCfg("robot"),
                            tray_pos_xyz=self._tray_pos,
                            tray_yaw_deg=self._tray_yaw_deg,
                            pocket_floor_z_local=self._pocket_floor_z,
                        ),
                    ],
                )
            ],
        )

    def get_events_cfg(self):
        return None

    def get_mimic_env_cfg(self, arm_mode: ArmMode):
        return None

    def get_metrics(self) -> list[MetricBase]:
        return [
            SuccessRateMetric(),
            ObjectPeakSpeedExceededRateMetric(self.product),
        ]

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(
            eye=(1.45, -1.15, 1.85),
            lookat=(0.45, 0.0, 1.12),
            resolution=(1280, 720),
        )
