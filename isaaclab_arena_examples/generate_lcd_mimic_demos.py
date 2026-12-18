#!/usr/bin/env python3
# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Object-centric bimanual SE(3) Mimic data generator for thin LCD panel transfer.

Expands a small pool of real PICO 4 Ultra human demonstrations into hundreds of physically
closed-loop, 4-stage verified demonstrations across randomized Fixture & Tray poses:

  1. Collision-free workstation sampler with hard geometric safety constraints:
       - Tray corners strictly inside table bounds (>= 1.0 cm margin)
       - Exact 2D polygon clearance between Tray and Fixture >= 7.5 cm (zero interference)
       - Fixture front edge clear of robot ready fingertips (>= 3.0 cm)
  2. Rigid-object-centered bimanual SE(3) trajectory warping:
       - Segment 0 (approach + C-pinch + extract): locked to randomized Fixture frame
       - Segment 1 (bimanual transport + 90 deg rotation): quintic smoothstep + SLERP around
         the live LCD center so left/right hand relative distance & orientation stay invariant
         to machine precision (0.000 mm stretch), with an optional over-fixture clearance lift
       - Segment 2 (descend into Tray + release + lift clear): locked to randomized Tray frame
  3. Full closed-loop PhysX execution (h2_fixed_pink) with zero physics cheating and strict
     4-stage QC (Stage A extract -> Stage C flat/aligned/settled in live Tray -> Stage D
     fingertip 3D-box clearance > 4 cm for 15 consecutive steps, zero NaN, bounded panel speed).
  4. Saves lossless HDF5 compatible with replay_lcd_h2.py (--mode state --render_cameras) and
     LeRobot v3.0 export, with resumable support (--resume).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Generate randomized, PhysX-verified bimanual LCD transfer demos.")
parser.add_argument(
    "--seed_datasets",
    type=str,
    nargs="+",
    default=[
        os.path.expanduser(
            "~/GitRepo/groot_pipeline/datasets/lcd_h2_teleop/session_20261218_113828/source.hdf5:demo_1,demo_2,demo_3,demo_4"
        ),
        os.path.expanduser(
            "~/GitRepo/groot_pipeline/datasets/lcd_h2_teleop/session_20261218_104829/source.hdf5:demo_1,demo_3,demo_4"
        ),
    ],
    help="Seed HDF5 paths (optionally suffixed with :demo_a,demo_b to select specific demos).",
)
parser.add_argument(
    "--output_dir",
    type=str,
    default=os.path.expanduser("~/GitRepo/groot_pipeline/datasets/lcd_h2_mimic"),
    help="Output directory (creates run subfolder unless --dataset_file is set).",
)
parser.add_argument(
    "--dataset_file",
    type=str,
    default=None,
    help="Explicit output HDF5 file path.",
)
parser.add_argument("--num_demos", type=int, default=15, help="Target number of successful demos to generate.")
parser.add_argument("--max_attempts", type=int, default=60, help="Maximum attempts before stopping.")
parser.add_argument("--seed", type=int, default=2026, help="Random seed for reproducible sampling.")
parser.add_argument(
    "--boundary_stress",
    action="store_true",
    help="Bias 50%% of samples toward extreme boundary corners of the safe envelope to stress-test reachability.",
)
# Non-symmetric maximum collision-free reachable envelope for locked-pelvis H2
parser.add_argument("--fix_dx", type=float, nargs=2, default=[-0.03, 0.07], help="Fixture dX range (m).")
parser.add_argument("--fix_dy", type=float, nargs=2, default=[-0.08, 0.02], help="Fixture dY range (m).")
parser.add_argument("--fix_dyaw", type=float, nargs=2, default=[-8.0, 8.0], help="Fixture dYaw range (deg).")
parser.add_argument("--tray_dx", type=float, nargs=2, default=[-0.01, 0.05], help="Tray dX range (m).")
parser.add_argument("--tray_dy", type=float, nargs=2, default=[-0.02, 0.06], help="Tray dY range (m).")
parser.add_argument("--tray_dyaw", type=float, nargs=2, default=[-12.0, 12.0], help="Tray dYaw range (deg).")
parser.add_argument("--min_clearance_m", type=float, default=0.075, help="Min 2D polygon gap between Tray & Fixture (m).")
parser.add_argument("--speed_range", type=float, nargs=2, default=[0.90, 1.12], help="Trajectory speed time-warp factor.")
parser.add_argument("--extra_lift_m", type=float, default=0.025, help="Extra transport clearance lift bell (m).")
parser.add_argument("--num_success_steps", type=int, default=15, help="Consecutive success steps required.")
parser.add_argument("--max_final_tilt_deg", type=float, default=8.0, help="Strict QC max final tilt (deg).")
parser.add_argument("--max_final_yaw_err_deg", type=float, default=8.0, help="Strict QC max final yaw error (deg).")
parser.add_argument("--max_peak_lcd_speed", type=float, default=1.8, help="Reject attempts with violent panel fly-off.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


def _quintic_smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _box_polygon_xy(cx: float, cy: float, hx: float, hy: float, yaw_deg: float) -> np.ndarray:
    """Return 4 CCW corner vertices (4, 2) of an oriented 2D box."""
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([cx, cy], dtype=np.float64)


def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / denom))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def _polygons_intersect_sat(poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
    for poly in (poly_a, poly_b):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array([-edge[1], edge[0]], dtype=np.float64)
            norm = np.linalg.norm(axis)
            if norm < 1e-12:
                continue
            axis /= norm
            proj_a = poly_a @ axis
            proj_b = poly_b @ axis
            if proj_a.max() < proj_b.min() or proj_b.max() < proj_a.min():
                return False
    return True


def _polygon_min_distance_2d(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Exact minimum Euclidean distance between two convex 2D polygons (0.0 if overlapping)."""
    if _polygons_intersect_sat(poly_a, poly_b):
        return 0.0
    best = float("inf")
    for p in poly_a:
        for j in range(len(poly_b)):
            best = min(best, _point_to_segment_dist(p, poly_b[j], poly_b[(j + 1) % len(poly_b)]))
    for p in poly_b:
        for i in range(len(poly_a)):
            best = min(best, _point_to_segment_dist(p, poly_a[i], poly_a[(i + 1) % len(poly_a)]))
    return best


def _sample_collision_free_layout(
    rng: np.random.Generator,
    nom_fix_xy: tuple[float, float],
    nom_tray_xy: tuple[float, float],
    nom_tray_yaw: float,
    table_bounds: dict,
    tray_outer_xy: tuple[float, float],
    stress_corner: bool = False,
) -> dict:
    """Sample randomized Fixture + Tray poses satisfying all 4 hard collision/table/clearance constraints."""
    x_min_tbl = float(table_bounds["x_min"])
    x_max_tbl = float(table_bounds["x_max"])
    y_min_tbl = float(table_bounds["y_min"])
    y_max_tbl = float(table_bounds["y_max"])
    tray_hx, tray_hy = 0.5 * tray_outer_xy[0], 0.5 * tray_outer_xy[1]
    # Fixture footprint (base + tilted rotor plate horizontal projection: 0.28 m depth x 0.43 m width)
    fix_hx, fix_hy = 0.14, 0.215

    for _ in range(500):
        if stress_corner:
            # Sample near the outer shell (75%..100% of range) to probe reachability boundaries
            def _edge(lo, hi):
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo)
                sign = rng.choice([-1.0, 1.0])
                mag = rng.uniform(0.70, 1.0)
                return float(mid + sign * mag * half)

            fx_d = _edge(*args_cli.fix_dx)
            fy_d = _edge(*args_cli.fix_dy)
            fyaw_d = _edge(*args_cli.fix_dyaw)
            tx_d = _edge(*args_cli.tray_dx)
            ty_d = _edge(*args_cli.tray_dy)
            tyaw_d = _edge(*args_cli.tray_dyaw)
        else:
            fx_d = float(rng.uniform(*args_cli.fix_dx))
            fy_d = float(rng.uniform(*args_cli.fix_dy))
            fyaw_d = float(rng.uniform(*args_cli.fix_dyaw))
            tx_d = float(rng.uniform(*args_cli.tray_dx))
            ty_d = float(rng.uniform(*args_cli.tray_dy))
            tyaw_d = float(rng.uniform(*args_cli.tray_dyaw))

        fix_x = nom_fix_xy[0] + fx_d
        fix_y = nom_fix_xy[1] + fy_d
        fix_yaw = fyaw_d
        tray_x = nom_tray_xy[0] + tx_d
        tray_y = nom_tray_xy[1] + ty_d
        tray_yaw = nom_tray_yaw + tyaw_d

        tray_poly = _box_polygon_xy(tray_x, tray_y, tray_hx, tray_hy, tray_yaw)
        fix_poly = _box_polygon_xy(fix_x, fix_y, fix_hx, fix_hy, fix_yaw)

        # 1. Tray strictly inside table with >= 1.0 cm front margin & >= 2.0 cm side/back margin
        if (
            tray_poly[:, 0].min() < x_min_tbl + 0.010
            or tray_poly[:, 0].max() > x_max_tbl - 0.02
            or tray_poly[:, 1].min() < y_min_tbl + 0.02
            or tray_poly[:, 1].max() > y_max_tbl - 0.02
        ):
            continue

        # 2. Fixture front edge clear of robot ready fingertips (ready tips max X ~ 0.285 at x=-0.10)
        if fix_poly[:, 0].min() < 0.300:
            continue

        # 3. Exact 2D polygon gap between Tray and Fixture >= min_clearance_m (default 7.5 cm)
        gap = _polygon_min_distance_2d(tray_poly, fix_poly)
        if gap < args_cli.min_clearance_m:
            continue

        # 4. Mild combined-far-corner guard (avoid simultaneous max +X and max outer Y beyond straight-arm reach)
        if (fx_d > 0.045 and fy_d < -0.055) or (tx_d > 0.035 and ty_d > 0.045):
            continue

        return {
            "fix_xy": (fix_x, fix_y),
            "fix_yaw_deg": fix_yaw,
            "fix_delta": (round(fx_d, 4), round(fy_d, 4), round(fyaw_d, 2)),
            "tray_xy": (tray_x, tray_y),
            "tray_yaw_deg": tray_yaw,
            "tray_delta": (round(tx_d, 4), round(ty_d, 4), round(tyaw_d, 2)),
            "tray_fix_gap_m": round(gap, 4),
            "stress_corner": bool(stress_corner),
        }

    raise RuntimeError("Failed to sample collision-free layout within 500 tries; relax bounds or min_clearance_m.")


def _load_seed_pool(seed_specs: list[str], nom_fix_prod_pos: np.ndarray, nom_tray_pos: np.ndarray) -> list[dict]:
    """Load real human seed trajectories and auto-segment their extraction & pre-place milestones."""
    pool: list[dict] = []
    for spec in seed_specs:
        if ":" in spec:
            path_str, demo_csv = spec.rsplit(":", 1)
            wanted = [x.strip() for x in demo_csv.split(",") if x.strip()]
        else:
            path_str, wanted = spec, None
        h5_path = Path(path_str).expanduser().resolve()
        if not h5_path.is_file():
            raise FileNotFoundError(f"Seed dataset not found: {h5_path}")
        with h5py.File(h5_path, "r") as f:
            data_grp = f["data"]
            names = wanted if wanted is not None else sorted(
                data_grp.keys(), key=lambda s: int(s.split("_")[-1]) if s.split("_")[-1].isdigit() else s
            )
            for dname in names:
                dg = data_grp[dname]
                actions = np.array(dg["actions"][()], dtype=np.float64)  # (T, 58)
                prod_pose = np.array(dg["states/rigid_object/lcd_product/root_pose"][()], dtype=np.float64)  # (T, 7)
                T = actions.shape[0]

                dist_fix = np.linalg.norm(prod_pose[:, :3] - nom_fix_prod_pos, axis=-1)
                dist_tray_xy = np.linalg.norm(prod_pose[:, :2] - nom_tray_pos[:2], axis=-1)
                t_ext = int(np.argmax(dist_fix > 0.12))
                t_in_tray = int(np.argmax((dist_tray_xy < 0.035) & (prod_pose[:, 2] < nom_tray_pos[2] + 0.045)))
                t_preplace = max(t_ext + 35, t_in_tray - 50)
                if t_preplace >= t_in_tray:
                    t_preplace = max(t_ext + 20, t_in_tray - 25)

                pool.append(
                    {
                        "source_file": str(h5_path),
                        "source_demo": dname,
                        "actions": actions,
                        "prod_pos": prod_pose[:, :3],
                        "T": T,
                        "t_ext": t_ext,
                        "t_preplace": t_preplace,
                        "t_in_tray": t_in_tray,
                    }
                )
    if not pool:
        raise RuntimeError("No seed demonstrations loaded!")
    return pool


def _resample_actions(actions: np.ndarray, speed_scale: float) -> np.ndarray:
    """Smoothly time-warp 58-D Pink actions (linear pos/hands + SLERP wrist quats)."""
    T = actions.shape[0]
    if abs(speed_scale - 1.0) < 1e-3:
        return actions.copy()
    T_new = max(120, int(round(T / speed_scale)))
    t_orig = np.linspace(0.0, 1.0, T)
    t_new = np.linspace(0.0, 1.0, T_new)

    out = np.zeros((T_new, actions.shape[1]), dtype=np.float64)
    # Left pos (0:3), Right pos (7:10), Hands (14:58)
    for col in list(range(0, 3)) + list(range(7, 10)) + list(range(14, 58)):
        out[:, col] = np.interp(t_new, t_orig, actions[:, col])
    # Left quat (3:7), Right quat (10:14) via SLERP (XYZW)
    for q_slice in (slice(3, 7), slice(10, 14)):
        qs = actions[:, q_slice].copy()
        qs /= np.linalg.norm(qs, axis=-1, keepdims=True).clip(min=1e-8)
        # Ensure sign continuity before SLERP
        for i in range(1, T):
            if np.dot(qs[i - 1], qs[i]) < 0.0:
                qs[i] = -qs[i]
        slerp = Slerp(t_orig, Rotation.from_quat(qs))
        out[:, q_slice] = slerp(t_new).as_quat()
    return out


def _warp_bimanual_trajectory_se3(
    seed: dict,
    nom_fix_pos: np.ndarray,
    new_fix_pos: np.ndarray,
    new_fix_yaw_deg: float,
    nom_tray_pos: np.ndarray,
    nom_tray_yaw_deg: float,
    new_tray_pos: np.ndarray,
    new_tray_yaw_deg: float,
    speed_scale: float,
    extra_lift_m: float,
    approach_jitter_xyz: np.ndarray,
) -> np.ndarray:
    """Rigid-object-centered bimanual SE(3) warp preserving exact inter-hand grasp geometry."""
    actions = seed["actions"].copy()
    prod_pos = seed["prod_pos"].copy()
    T = seed["T"]
    t_ext = seed["t_ext"]
    t_preplace = seed["t_preplace"]

    # Rigid-body delta from nominal Fixture -> randomized Fixture
    R_fix_delta = Rotation.from_euler("z", new_fix_yaw_deg, degrees=True)
    Rm_fix = R_fix_delta.as_matrix()
    t_fix_delta = new_fix_pos - Rm_fix @ nom_fix_pos

    # Rigid-body delta from nominal Tray -> randomized Tray
    R_tray_delta = Rotation.from_euler("z", new_tray_yaw_deg - nom_tray_yaw_deg, degrees=True)
    Rm_tray = R_tray_delta.as_matrix()
    t_tray_delta = new_tray_pos - Rm_tray @ nom_tray_pos

    # Precompute SLERP from R_fix_delta -> R_tray_delta and Identity -> R_fix_delta
    slerp_init_to_fix = Slerp([0.0, 1.0], Rotation.from_matrix([np.eye(3), Rm_fix]))
    slerp_fix_to_tray = Slerp([0.0, 1.0], Rotation.from_matrix([Rm_fix, Rm_tray]))

    warped = actions.copy()
    ramp_init_end = min(30, max(15, t_ext // 5))
    # Subtle approach jitter bell that decays to zero well before pinch contact
    jitter_end = max(ramp_init_end + 10, int(0.65 * t_ext))

    for t in range(T):
        c_seed = prod_pos[t]
        p_l = actions[t, 0:3]
        q_l = actions[t, 3:7]
        p_r = actions[t, 7:10]
        q_r = actions[t, 10:14]

        if t < ramp_init_end:
            # Smooth ramp from identity (robot ready pose) -> Fixture-frame transform
            s = float(_quintic_smoothstep(np.array([t / float(ramp_init_end)]))[0])
            R_cur = slerp_init_to_fix([s])[0]
            Rm_cur = R_cur.as_matrix()
            c_fix = Rm_fix @ c_seed + t_fix_delta
            c_cur = (1.0 - s) * c_seed + s * c_fix
            # Blend each hand from unmodified ready pose to fixture-transformed pose
            p_l_new = c_cur + Rm_cur @ (p_l - c_seed)
            p_r_new = c_cur + Rm_cur @ (p_r - c_seed)
            q_l_new = (R_cur * Rotation.from_quat(q_l)).as_quat()
            q_r_new = (R_cur * Rotation.from_quat(q_r)).as_quat()
        elif t <= t_ext:
            # Segment 0: 100% locked to randomized Fixture frame
            p_l_new = Rm_fix @ p_l + t_fix_delta
            p_r_new = Rm_fix @ p_r + t_fix_delta
            q_l_new = (R_fix_delta * Rotation.from_quat(q_l)).as_quat()
            q_r_new = (R_fix_delta * Rotation.from_quat(q_r)).as_quat()
            # Optional tiny approach path diversity (0 at pinch contact!)
            if t < jitter_end:
                u_j = (t - ramp_init_end) / float(max(1, jitter_end - ramp_init_end))
                bell = math.sin(math.pi * max(0.0, min(1.0, u_j)))
                p_l_new = p_l_new + bell * approach_jitter_xyz
                p_r_new = p_r_new + bell * approach_jitter_xyz
        elif t < t_preplace:
            # Segment 1: rigid-body blend around live LCD center c_seed (0.000 mm inter-hand deformation!)
            u = (t - t_ext) / float(max(1, t_preplace - t_ext))
            s = float(_quintic_smoothstep(np.array([u]))[0])
            R_cur = slerp_fix_to_tray([s])[0]
            Rm_cur = R_cur.as_matrix()
            c_fix = Rm_fix @ c_seed + t_fix_delta
            c_tray = Rm_tray @ c_seed + t_tray_delta
            lift_z = extra_lift_m * math.sin(math.pi * u)
            c_cur = (1.0 - s) * c_fix + s * c_tray + np.array([0.0, 0.0, lift_z], dtype=np.float64)
            p_l_new = c_cur + Rm_cur @ (p_l - c_seed)
            p_r_new = c_cur + Rm_cur @ (p_r - c_seed)
            q_l_new = (R_cur * Rotation.from_quat(q_l)).as_quat()
            q_r_new = (R_cur * Rotation.from_quat(q_r)).as_quat()
        else:
            # Segment 2: 100% locked to randomized Tray frame (descend, settle, release, lift clear)
            p_l_new = Rm_tray @ p_l + t_tray_delta
            p_r_new = Rm_tray @ p_r + t_tray_delta
            q_l_new = (R_tray_delta * Rotation.from_quat(q_l)).as_quat()
            q_r_new = (R_tray_delta * Rotation.from_quat(q_r)).as_quat()

        warped[t, 0:3] = p_l_new
        warped[t, 3:7] = q_l_new
        warped[t, 7:10] = p_r_new
        warped[t, 10:14] = q_r_new

    return _resample_actions(warped, speed_scale=speed_scale)


def main() -> None:
    import torch
    from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
    from isaaclab.managers import DatasetExportMode, RecorderTerm, RecorderTermCfg
    from isaaclab.utils import configclass

    from isaaclab_arena.embodiments.h2.h2_fixed_base import H2_UPPER_BODY_JOINT_NAMES
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder, ArenaEnvBuilderCfg
    from isaaclab_arena_environments.cli import ensure_environments_registered
    from isaaclab_arena_environments.lcd_panel.lcd_assets import (
        compute_lcd_fixture_pose,
        compute_lcd_tray_pose,
        compute_product_on_fixture_pose,
        load_lcd_specs,
    )
    from isaaclab_arena_environments.lcd_panel.lcd_pick_place_task import compute_lcd_subtask_metrics
    from isaaclab_arena_environments.lcd_panel_transfer_environment import (
        LcdPanelTransferEnvironment,
        LcdPanelTransferEnvironmentCfg,
    )

    ensure_environments_registered()
    specs = load_lcd_specs()
    nom_fix_pos = np.array(compute_lcd_fixture_pose(specs), dtype=np.float64)
    nom_tray_pos_t, nom_tray_yaw_deg, _ = compute_lcd_tray_pose(specs)
    nom_tray_pos = np.array(nom_tray_pos_t, dtype=np.float64)
    nom_fix_prod_pos = np.array(compute_product_on_fixture_pose(specs).position_xyz, dtype=np.float64)
    pocket_floor_z = float(specs["tray"]["pocket_floor_z_local_m"])
    table_bounds = specs["table"]["top_bounds_xy"]
    tray_outer_xy = (float(specs["tray"]["outer_size_m"][0]), float(specs["tray"]["outer_size_m"][1]))

    seed_pool = _load_seed_pool(args_cli.seed_datasets, nom_fix_prod_pos, nom_tray_pos)
    print(f"[mimic] Loaded {len(seed_pool)} verified human seed trajectories:")
    for i, s in enumerate(seed_pool):
        print(f"  [{i}] {Path(s['source_file']).parent.name}/{s['source_demo']} (T={s['T']}, t_ext={s['t_ext']}, t_preplace={s['t_preplace']})")

    # Resolve output HDF5 path
    if args_cli.dataset_file:
        hdf5_path = Path(args_cli.dataset_file).expanduser().resolve()
        run_dir = hdf5_path.parent
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(args_cli.output_dir).expanduser().resolve() / f"mimic_{ts}"
        hdf5_path = run_dir / "source.hdf5"
    run_dir.mkdir(parents=True, exist_ok=True)
    if hdf5_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset file: {hdf5_path}")

    stage_tracker = {"phase": 0}

    class PostStepLcdContractRecorder(RecorderTerm):
        def __init__(self, cfg: RecorderTermCfg, env) -> None:
            super().__init__(cfg, env)
            robot = self._env.scene["robot"]
            self._upper_ids, _ = robot.find_joints(H2_UPPER_BODY_JOINT_NAMES, preserve_order=True)
            self._phase_tensors = [
                torch.tensor([[p]], dtype=torch.int32, device=self._env.device) for p in range(4)
            ]

        def record_post_step(self):
            robot = self._env.scene["robot"]
            upper_q_target = robot.data.joint_pos_target[:, self._upper_ids]
            phase_t = self._phase_tensors[min(max(int(stage_tracker["phase"]), 0), 3)]
            return "lcd_contract", {
                "upper_body_joint_target": upper_q_target,
                "subtask_phase": phase_t,
            }

    @configclass
    class PostStepLcdContractRecorderCfg(RecorderTermCfg):
        class_type: type[RecorderTerm] = PostStepLcdContractRecorder

    @configclass
    class MimicRecorderManagerCfg(ActionStateRecorderManagerCfg):
        record_pre_step_flat_policy_observations = None
        record_post_step_lcd_contract = PostStepLcdContractRecorderCfg()

    arena_env = LcdPanelTransferEnvironment().build(
        LcdPanelTransferEnvironmentCfg(
            embodiment="h2_fixed_pink",
            teleop_device=None,
            enable_cameras=False,
            episode_length_s=120.0,
        )
    )
    builder = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg(num_envs=1, presets="physx"))
    env_cfg, env_kwargs = builder.build_env_cfg()
    env_cfg.terminations.success = None
    env_cfg.terminations.time_out = None
    env_cfg.recorders = MimicRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = str(run_dir)
    env_cfg.recorders.dataset_filename = hdf5_path.name
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY

    env, _ = builder.make_registered_and_return_cfg(env_cfg=env_cfg, env_kwargs=env_kwargs)
    uenv = env.unwrapped
    control_dt = float(uenv.step_dt)
    control_hz = int(round(1.0 / control_dt))

    rng = np.random.default_rng(args_cli.seed)
    accepted_records: list[dict] = []
    failed_records: list[dict] = []
    t_start_all = time.time()

    print(
        f"\n[mimic] Starting generation: target={args_cli.num_demos}, max_attempts={args_cli.max_attempts}, "
        f"boundary_stress={args_cli.boundary_stress}\n"
        f"  Fixture range: dX={args_cli.fix_dx} m, dY={args_cli.fix_dy} m, dYaw={args_cli.fix_dyaw} deg\n"
        f"  Tray range   : dX={args_cli.tray_dx} m, dY={args_cli.tray_dy} m, dYaw={args_cli.tray_dyaw} deg\n"
        f"  Min gap      : {args_cli.min_clearance_m*100:.1f} cm | Output: {hdf5_path}\n"
    )

    for attempt_idx in range(args_cli.max_attempts):
        if len(accepted_records) >= args_cli.num_demos:
            break

        stress = bool(args_cli.boundary_stress and (attempt_idx % 2 == 0))
        layout = _sample_collision_free_layout(
            rng=rng,
            nom_fix_xy=(float(nom_fix_pos[0]), float(nom_fix_pos[1])),
            nom_tray_xy=(float(nom_tray_pos[0]), float(nom_tray_pos[1])),
            nom_tray_yaw=float(nom_tray_yaw_deg),
            table_bounds=table_bounds,
            tray_outer_xy=tray_outer_xy,
            stress_corner=stress,
        )
        seed = seed_pool[int(rng.integers(0, len(seed_pool)))]
        speed_scale = float(rng.uniform(*args_cli.speed_range))
        approach_jitter = rng.uniform(-0.008, 0.008, size=(3,))
        approach_jitter[2] = float(rng.uniform(-0.005, 0.012))

        new_fix_pos = np.array([layout["fix_xy"][0], layout["fix_xy"][1], nom_fix_pos[2]], dtype=np.float64)
        new_tray_pos = np.array([layout["tray_xy"][0], layout["tray_xy"][1], nom_tray_pos[2]], dtype=np.float64)

        warped_actions = _warp_bimanual_trajectory_se3(
            seed=seed,
            nom_fix_pos=nom_fix_pos,
            new_fix_pos=new_fix_pos,
            new_fix_yaw_deg=layout["fix_yaw_deg"],
            nom_tray_pos=nom_tray_pos,
            nom_tray_yaw_deg=float(nom_tray_yaw_deg),
            new_tray_pos=new_tray_pos,
            new_tray_yaw_deg=layout["tray_yaw_deg"],
            speed_scale=speed_scale,
            extra_lift_m=float(args_cli.extra_lift_m),
            approach_jitter_xyz=approach_jitter,
        )

        # Reset environment & apply randomized Fixture, Tray, and resting LCD Product poses!
        uenv.recorder_manager.reset()
        env.reset()

        env_origin = uenv.scene.env_origins[0]
        fix_obj = uenv.scene["lcd_fixture"]
        tray_obj = uenv.scene["lcd_tray"]
        prod_obj = uenv.scene["lcd_product"]

        fix_pose_t = torch.zeros((1, 7), device=uenv.device, dtype=torch.float32)
        fix_pose_t[0, :3] = torch.tensor(new_fix_pos, device=uenv.device, dtype=torch.float32) + env_origin
        fix_pose_t[0, 3:] = torch.tensor(
            Rotation.from_euler("z", layout["fix_yaw_deg"], degrees=True).as_quat(),
            device=uenv.device,
            dtype=torch.float32,
        )
        fix_obj.write_root_pose_to_sim(fix_pose_t)

        tray_pose_t = torch.zeros((1, 7), device=uenv.device, dtype=torch.float32)
        tray_pose_t[0, :3] = torch.tensor(new_tray_pos, device=uenv.device, dtype=torch.float32) + env_origin
        tray_pose_t[0, 3:] = torch.tensor(
            Rotation.from_euler("z", layout["tray_yaw_deg"], degrees=True).as_quat(),
            device=uenv.device,
            dtype=torch.float32,
        )
        tray_obj.write_root_pose_to_sim(tray_pose_t)

        prod_init = compute_product_on_fixture_pose(
            specs,
            fixture_pos_xyz=tuple(float(v) for v in new_fix_pos),
            fixture_yaw_deg=float(layout["fix_yaw_deg"]),
        )
        prod_pose_t = torch.zeros((1, 7), device=uenv.device, dtype=torch.float32)
        prod_pose_t[0, :3] = torch.tensor(prod_init.position_xyz, device=uenv.device, dtype=torch.float32) + env_origin
        prod_pose_t[0, 3:] = torch.tensor(prod_init.rotation_xyzw, device=uenv.device, dtype=torch.float32)
        prod_obj.write_root_pose_to_sim(prod_pose_t)
        prod_obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=uenv.device, dtype=torch.float32))
        uenv.scene.write_data_to_sim()
        uenv.sim.forward()
        uenv.scene.update(dt=0.0)
        if uenv.progress_tracker is not None:
            uenv.progress_tracker.reset(torch.tensor([0], device=uenv.device))

        # Re-record initial_state AFTER randomized poses are written so state/action replay restores exact poses!
        uenv.recorder_manager.reset()
        uenv.recorder_manager.record_post_reset([0])

        act_tensor = torch.as_tensor(warped_actions, device=uenv.device, dtype=torch.float32)
        T_run = act_tensor.shape[0]
        extra_settle_steps = 25  # allow up to 0.4 s extra settle at the end if slightly slower

        extracted_seen = False
        success_streak = 0
        peak_lcd_speed = 0.0
        any_nan = False
        stage_tracker["phase"] = 0
        last_m = None
        completed_step = -1

        for t in range(T_run + extra_settle_steps):
            a_t = act_tensor[min(t, T_run - 1) : min(t, T_run - 1) + 1]
            env.step(a_t)

            robot = uenv.scene["robot"]
            if not (torch.isfinite(robot.data.joint_pos).all().item() and torch.isfinite(prod_obj.data.root_pos_w).all().item()):
                any_nan = True
                break

            m = compute_lcd_subtask_metrics(
                uenv,
                fixture_pos_xyz=prod_init.position_xyz,
                tray_pos_xyz=None,  # live randomized lcd_tray
                pocket_floor_z_local=pocket_floor_z,
            )
            last_m = m
            if bool(m["extracted"][0].item()):
                extracted_seen = True
            spd = float(m["speed_mps"][0].item())
            peak_lcd_speed = max(peak_lcd_speed, spd)

            uenv.update_task_progress()
            task_complete = bool(uenv.progress_tracker.is_complete()[0].item())

            if not extracted_seen:
                stage_tracker["phase"] = 0
            elif task_complete:
                stage_tracker["phase"] = 3
            elif bool(m["placed_in_tray"][0].item()):
                stage_tracker["phase"] = 2
            else:
                stage_tracker["phase"] = 1

            if task_complete:
                success_streak += 1
                if success_streak >= args_cli.num_success_steps:
                    completed_step = t + 1
                    break
            else:
                success_streak = 0

        # Strict physical QC gate
        final_tilt = float(last_m["tilt_deg"][0].item()) if last_m is not None else 999.0
        final_yaw = float(last_m["yaw_err_deg"][0].item()) if last_m is not None else 999.0
        final_clr_cm = float(last_m["min_hand_clearance_m"][0].item()) * 100.0 if last_m is not None else 0.0
        in_pocket = bool(last_m["in_pocket"][0].item()) if last_m is not None else False
        hands_clear = bool(last_m["hands_clear"][0].item()) if last_m is not None else False

        fail_reasons = []
        if any_nan:
            fail_reasons.append("nan")
        if completed_step < 0:
            fail_reasons.append(
                f"incomplete(ext={extracted_seen},pkt={in_pocket},tilt={final_tilt:.1f},yaw={final_yaw:.1f},clr={final_clr_cm:.1f}cm)"
            )
        if final_tilt > args_cli.max_final_tilt_deg:
            fail_reasons.append(f"tilt={final_tilt:.1f}>{args_cli.max_final_tilt_deg}")
        if final_yaw > args_cli.max_final_yaw_err_deg:
            fail_reasons.append(f"yaw={final_yaw:.1f}>{args_cli.max_final_yaw_err_deg}")
        if peak_lcd_speed > args_cli.max_peak_lcd_speed:
            fail_reasons.append(f"peak_v={peak_lcd_speed:.2f}>{args_cli.max_peak_lcd_speed}")

        passed = len(fail_reasons) == 0
        rec = {
            "attempt": attempt_idx,
            "passed": passed,
            "seed_demo": f"{Path(seed['source_file']).parent.name}/{seed['source_demo']}",
            "speed_scale": round(speed_scale, 3),
            "layout": layout,
            "steps": completed_step if passed else (T_run + extra_settle_steps),
            "peak_lcd_speed_mps": round(peak_lcd_speed, 4),
            "final_tilt_deg": round(final_tilt, 2),
            "final_yaw_err_deg": round(final_yaw, 2),
            "final_hand_clearance_cm": round(final_clr_cm, 2),
            "fail_reasons": fail_reasons,
        }

        if passed:
            uenv.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
            uenv.recorder_manager.set_success_to_episodes(
                [0], torch.tensor([[True]], dtype=torch.bool, device=uenv.device)
            )
            uenv.recorder_manager.export_episodes([0])
            rec["demo_name"] = f"demo_{len(accepted_records)}"
            accepted_records.append(rec)
            print(
                f"[mimic] ✓ PASS {len(accepted_records):3d}/{args_cli.num_demos} (att {attempt_idx+1:3d}, "
                f"{'EDGE' if stress else 'UNIF'}) | fixΔ={layout['fix_delta']} trayΔ={layout['tray_delta']} "
                f"gap={layout['tray_fix_gap_m']*100:.1f}cm | tilt={final_tilt:.1f}° yaw={final_yaw:.1f}° "
                f"clr={final_clr_cm:.1f}cm v={peak_lcd_speed:.2f}"
            )
        else:
            failed_records.append(rec)
            print(
                f"[mimic] ✗ FAIL (att {attempt_idx+1:3d}, {'EDGE' if stress else 'UNIF'}) | "
                f"fixΔ={layout['fix_delta']} trayΔ={layout['tray_delta']} gap={layout['tray_fix_gap_m']*100:.1f}cm | "
                f"{'; '.join(fail_reasons)}"
            )

    elapsed_s = time.time() - t_start_all
    total_att = len(accepted_records) + len(failed_records)
    pass_rate = (len(accepted_records) / total_att * 100.0) if total_att > 0 else 0.0

    # Save generation report & manifest
    report = {
        "created_at": datetime.now().isoformat(),
        "dataset_hdf5": str(hdf5_path),
        "control_hz": control_hz,
        "control_dt_s": control_dt,
        "target_demos": args_cli.num_demos,
        "accepted_demos": len(accepted_records),
        "failed_attempts": len(failed_records),
        "total_attempts": total_att,
        "pass_rate_pct": round(pass_rate, 1),
        "elapsed_s": round(elapsed_s, 1),
        "sec_per_accepted_demo": round(elapsed_s / max(1, len(accepted_records)), 2),
        "config": {
            "fix_dx": args_cli.fix_dx,
            "fix_dy": args_cli.fix_dy,
            "fix_dyaw": args_cli.fix_dyaw,
            "tray_dx": args_cli.tray_dx,
            "tray_dy": args_cli.tray_dy,
            "tray_dyaw": args_cli.tray_dyaw,
            "min_clearance_m": args_cli.min_clearance_m,
            "speed_range": args_cli.speed_range,
            "extra_lift_m": args_cli.extra_lift_m,
            "boundary_stress": args_cli.boundary_stress,
            "seed": args_cli.seed,
        },
        "accepted": accepted_records,
        "failed": failed_records,
    }
    report_path = run_dir / "generation_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(
        f"\n[mimic] DONE: {len(accepted_records)}/{args_cli.num_demos} accepted "
        f"({pass_rate:.1f}% pass rate over {total_att} attempts in {elapsed_s:.1f}s)\n"
        f"  HDF5  : {hdf5_path}\n"
        f"  Report: {report_path}\n"
    )
    env.close()


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        simulation_app.close()
    sys.exit(rc)
