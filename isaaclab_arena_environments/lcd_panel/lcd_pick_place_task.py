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


def lcd_extracted_from_fixture(
    env: ManagerBasedRLEnv,
    product_cfg: SceneEntityCfg,
    fixture_pos_xyz: tuple[float, float, float],
    min_clearance_m: float = 0.08,
) -> torch.Tensor:
    """Stage A: LCD panel lifted/extracted away from the fixture resting pose."""
    product = env.scene[product_cfg.name]
    pos_w = product.data.root_pos_w - env.scene.env_origins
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
    min_hand_clearance_m: float = 0.08,
) -> torch.Tensor:
    """Stages C & D: LCD panel rests flat, aligned, and settled inside Tray pocket with both hands clear."""
    product = env.scene[product_cfg.name]
    pos_w = product.data.root_pos_w - env.scene.env_origins
    quat_xyzw = product.data.root_quat_w  # Isaac Lab 3.0 XYZW
    vel_w = product.data.root_lin_vel_w

    target_z = tray_pos_xyz[2] + pocket_floor_z_local + 0.002
    yaw_rad = float(np.deg2rad(tray_yaw_deg))
    c_yaw = float(np.cos(yaw_rad))
    s_yaw = float(np.sin(yaw_rad))

    # Transform XY displacement into rotated Tray local frame
    dx_w = pos_w[:, 0] - tray_pos_xyz[0]
    dy_w = pos_w[:, 1] - tray_pos_xyz[1]
    dx_local = torch.abs(c_yaw * dx_w + s_yaw * dy_w)
    dy_local = torch.abs(-s_yaw * dx_w + c_yaw * dy_w)
    dz = torch.abs(pos_w[:, 2] - target_z)
    in_pocket = (dx_local < xy_tol_m) & (dy_local < xy_tol_m) & (dz < z_tol_m)

    # Panel normal (local +Z) alignment with world +Z
    qx, qy, qz, qw = quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2], quat_xyzw[:, 3]
    nz = 1.0 - 2.0 * (qx * qx + qy * qy)
    cos_thresh = float(np.cos(np.deg2rad(max_tilt_deg)))
    is_flat = torch.abs(nz) >= cos_thresh

    # Panel long-edge (local +X) alignment with Tray long-edge (symmetric 0 / 180 deg)
    px_x = 1.0 - 2.0 * (qy * qy + qz * qz)
    px_y = 2.0 * (qx * qy + qw * qz)
    yaw_align = torch.abs(px_x * c_yaw + px_y * s_yaw)
    is_aligned = yaw_align >= float(np.cos(np.deg2rad(max_yaw_err_deg)))

    speed = torch.linalg.norm(vel_w, dim=-1)
    is_settled = speed < max_speed_mps

    # Hands clear of the panel center
    robot = env.scene[robot_cfg.name]
    l_ids, _ = robot.find_bodies("left_hand_flange")
    r_ids, _ = robot.find_bodies("right_hand_flange")
    l_pos = robot.data.body_pos_w[:, l_ids[0], :] - env.scene.env_origins
    r_pos = robot.data.body_pos_w[:, r_ids[0], :] - env.scene.env_origins
    hands_clear = (torch.linalg.norm(l_pos - pos_w, dim=-1) > min_hand_clearance_m) & (
        torch.linalg.norm(r_pos - pos_w, dim=-1) > min_hand_clearance_m
    )

    return in_pocket & is_flat & is_aligned & is_settled & hands_clear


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
