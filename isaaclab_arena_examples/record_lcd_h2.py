#!/usr/bin/env python3
# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Lossless HDF5 demonstration recorder for LCD panel bimanual transfer (H2 Plus + Sharpa 22-DoF).

Uses Isaac Lab 3.0's native ActionStateRecorderManagerCfg (HDF5DatasetFileHandler) so exported
demos are directly compatible with Isaac Lab Mimic, replay_lcd_h2.py, and LeRobot v3.0 export.

Controller shortcuts (identical to teleop_lcd_h2.py):
  - Right A: Play (aligns current controller poses to robot wrists and starts recording)
  - Right B: Reset / Discard current attempt (does NOT save incomplete attempts)
  - Trigger: Proportional zero-interference C-shape opposing pinch [0.0 .. 1.0]

By default, 3-camera RTX rendering is OFF during live PICO teleop to keep VR latency low;
use replay_lcd_h2.py (--mode state --render_cameras) to render pixel-exact 3-camera RGB and
H.264 preview videos offline after recording, or pass --live_cameras to record RGB live.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Record lossless HDF5 demonstrations for lcd_panel_transfer.")
parser.add_argument(
    "--output_dir",
    type=str,
    default=os.path.expanduser("~/GitRepo/groot_pipeline/datasets/lcd_h2_teleop"),
    help="Base directory where timestamped recording session folder is created.",
)
parser.add_argument(
    "--dataset_file",
    type=str,
    default=None,
    help="Optional explicit HDF5 output path (overrides --output_dir timestamped folder).",
)
parser.add_argument(
    "--num_demos",
    type=int,
    default=5,
    help="Target number of successful demonstrations to record (0 = unlimited until closed).",
)
parser.add_argument(
    "--num_success_steps",
    type=int,
    default=15,
    help="Consecutive 60 Hz steps with 4-stage success before concluding and saving a demo (default 15 = 0.25 s).",
)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=120.0,
    help="Maximum duration per attempt in seconds before auto-discarding.",
)
parser.add_argument(
    "--live_cameras",
    action="store_true",
    help="Enable 3-camera RGB rendering during live teleop (default OFF for max VR FPS; render offline via replay_lcd_h2.py).",
)
parser.add_argument(
    "--auto_smoke",
    action="store_true",
    help="Headless automated CI self-test: runs a scripted smoke episode and verifies HDF5 export.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.live_cameras:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


def _quat_xyzw_to_rot6d(quat_xyzw):
    """Convert XYZW quaternion tensor (N, 4) to 6-D rotation [r00, r10, r20, r01, r11, r21] (first two columns of R)."""
    import torch

    qx, qy, qz, qw = quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2], quat_xyzw[:, 3]
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r10 = 2.0 * (qx * qy + qw * qz)
    r20 = 2.0 * (qx * qz - qw * qy)
    r01 = 2.0 * (qx * qy - qw * qz)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r21 = 2.0 * (qy * qz + qw * qx)
    return torch.stack([r00, r10, r20, r01, r11, r21], dim=-1)


def main() -> None:
    import numpy as np
    import torch
    from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
    from isaaclab.managers import DatasetExportMode, RecorderTerm, RecorderTermCfg
    from isaaclab.utils import configclass
    from isaaclab_teleop import create_isaac_teleop_device

    from isaaclab_arena.embodiments.h2.h2_fixed_base import (
        H2_HAND_JOINT_NAMES,
        H2_UPPER_BODY_JOINT_NAMES,
        get_eef_pos_pelvis_frame,
        get_eef_quat_pelvis_frame,
    )
    from isaaclab_arena.embodiments.h2.h2_teleop import (
        get_default_open_c_hand_action,
        pop_h2_controller_button_events,
        set_h2_teleop_active,
        set_h2_teleop_home_poses,
    )
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder, ArenaEnvBuilderCfg
    from isaaclab_arena.terms.recorders import PreStepFlatCameraObservationsRecorderCfg
    from isaaclab_arena_environments.cli import ensure_environments_registered
    from isaaclab_arena_environments.lcd_panel.lcd_assets import (
        compute_lcd_tray_pose,
        compute_product_on_fixture_pose,
        load_lcd_specs,
    )
    from isaaclab_arena_environments.lcd_panel.lcd_pick_place_task import compute_lcd_subtask_metrics
    from isaaclab_arena_environments.lcd_panel_transfer_environment import (
        LcdPanelTransferEnvironment,
        LcdPanelTransferEnvironmentCfg,
    )
    from isaaclab.managers import SceneEntityCfg

    ensure_environments_registered()
    specs = load_lcd_specs()
    fixture_prod_pos = compute_product_on_fixture_pose(specs).position_xyz
    tray_pos, tray_yaw_deg, _ = compute_lcd_tray_pose(specs)
    pocket_floor_z = float(specs["tray"]["pocket_floor_z_local_m"])

    # Resolve output HDF5 path
    if args_cli.dataset_file:
        hdf5_path = Path(args_cli.dataset_file).expanduser().resolve()
        session_dir = hdf5_path.parent
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = Path(args_cli.output_dir).expanduser().resolve() / f"session_{ts}"
        hdf5_path = session_dir / "source.hdf5"
    session_dir.mkdir(parents=True, exist_ok=True)
    if hdf5_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset file: {hdf5_path}")

    # Track live subtask phase for recording & HUD printing
    stage_tracker = {"extracted_seen": False, "phase": 0}

    class PostStepLcdContractRecorder(RecorderTerm):
        """Records Stage 3 Section 7.1 contract fields (61-D joint targets, 9-D XYZ_ROT6D EEF, LCD pose, subtask phase)."""

        def __init__(self, cfg: RecorderTermCfg, env) -> None:
            super().__init__(cfg, env)
            robot = self._env.scene["robot"]
            self._upper_ids, _ = robot.find_joints(H2_UPPER_BODY_JOINT_NAMES, preserve_order=True)
            self._robot_cfg = SceneEntityCfg("robot")

        def record_post_step(self):
            robot = self._env.scene["robot"]
            product = self._env.scene["lcd_product"]
            env_origins = self._env.scene.env_origins

            upper_q_target = robot.data.joint_pos_target[:, self._upper_ids]
            upper_q_pos = robot.data.joint_pos[:, self._upper_ids]
            upper_q_vel = robot.data.joint_vel[:, self._upper_ids]

            l_pos_p = get_eef_pos_pelvis_frame(self._env, self._robot_cfg, "left_hand_flange")
            l_quat_p = get_eef_quat_pelvis_frame(self._env, self._robot_cfg, "left_hand_flange")
            r_pos_p = get_eef_pos_pelvis_frame(self._env, self._robot_cfg, "right_hand_flange")
            r_quat_p = get_eef_quat_pelvis_frame(self._env, self._robot_cfg, "right_hand_flange")
            l_eef_9d = torch.cat([l_pos_p, _quat_xyzw_to_rot6d(l_quat_p)], dim=-1)
            r_eef_9d = torch.cat([r_pos_p, _quat_xyzw_to_rot6d(r_quat_p)], dim=-1)

            lcd_pos = product.data.root_pos_w - env_origins
            lcd_quat = product.data.root_quat_w
            lcd_pose = torch.cat([lcd_pos, lcd_quat], dim=-1)
            phase_t = torch.tensor([[stage_tracker["phase"]]], dtype=torch.int32, device=self._env.device)

            return "lcd_contract", {
                "upper_body_joint_target": upper_q_target,
                "upper_body_joint_pos": upper_q_pos,
                "upper_body_joint_vel": upper_q_vel,
                "left_eef_rot6d_pelvis": l_eef_9d,
                "right_eef_rot6d_pelvis": r_eef_9d,
                "lcd_pose_env": lcd_pose,
                "subtask_phase": phase_t,
            }

    @configclass
    class PostStepLcdContractRecorderCfg(RecorderTermCfg):
        class_type: type[RecorderTerm] = PostStepLcdContractRecorder

    if args_cli.live_cameras:

        @configclass
        class LcdRecorderManagerCfg(ActionStateRecorderManagerCfg):
            record_post_step_lcd_contract = PostStepLcdContractRecorderCfg()
            record_pre_step_flat_camera_observations = PreStepFlatCameraObservationsRecorderCfg()

    else:

        @configclass
        class LcdRecorderManagerCfg(ActionStateRecorderManagerCfg):
            record_post_step_lcd_contract = PostStepLcdContractRecorderCfg()

    arena_env = LcdPanelTransferEnvironment().build(
        LcdPanelTransferEnvironmentCfg(
            embodiment="h2_fixed_pink",
            teleop_device=None if args_cli.auto_smoke else "openxr",
            enable_cameras=args_cli.live_cameras,
            episode_length_s=args_cli.episode_length_s,
        )
    )
    builder = ArenaEnvBuilder(
        arena_env,
        ArenaEnvBuilderCfg(num_envs=1, presets="physx"),
    )
    env_cfg, env_kwargs = builder.build_env_cfg()
    # Disable automatic success/timeout reset inside env.step() so we hold num_success_steps before export!
    env_cfg.terminations.success = None
    env_cfg.terminations.time_out = None
    env_cfg.recorders = LcdRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = str(session_dir)
    env_cfg.recorders.dataset_filename = hdf5_path.name
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY

    env, env_cfg = builder.make_registered_and_return_cfg(env_cfg=env_cfg, env_kwargs=env_kwargs)
    uenv = env.unwrapped

    # Compute exact control dt and step frequency
    control_dt = float(uenv.step_dt)
    control_hz = int(round(1.0 / control_dt))
    max_steps_per_attempt = int(round(args_cli.episode_length_s / control_dt))

    running = False
    should_reset = False

    def _read_live_flange_poses_env_frame():
        robot = uenv.scene["robot"]
        env_origin = uenv.scene.env_origins
        l_idx = robot.find_bodies("left_hand_flange")[0][0]
        r_idx = robot.find_bodies("right_hand_flange")[0][0]
        l_pos = robot.data.body_pos_w[:, l_idx, :] - env_origin
        r_pos = robot.data.body_pos_w[:, r_idx, :] - env_origin
        l_quat = robot.data.body_quat_w[:, l_idx, :]
        r_quat = robot.data.body_quat_w[:, r_idx, :]
        return torch.cat([l_pos, l_quat], dim=-1), torch.cat([r_pos, r_quat], dim=-1)

    def _activate_play(source: str) -> None:
        nonlocal running
        if running:
            return
        l_pose, r_pose = _read_live_flange_poses_env_frame()
        set_h2_teleop_home_poses(
            l_pose[0].detach().cpu().numpy(),
            r_pose[0].detach().cpu().numpy(),
            reset_pose=False,
        )
        set_h2_teleop_active(True)
        running = True
        print(f"[record] PLAY ({source}) -> recording attempt (A=Play, B=Reset/Discard, Trigger=C-pinch)")

    def _pause_teleop(source: str) -> None:
        nonlocal running
        if not running:
            return
        running = False
        set_h2_teleop_active(False)
        print(f"[record] PAUSED ({source}) -> press A (or XR Play) to resume")

    def on_start():
        _activate_play("XR panel START")

    def on_stop():
        _pause_teleop("XR panel STOP")

    def on_reset():
        nonlocal should_reset
        should_reset = True
        print("[record] RESET (XR panel) -> discarding current attempt")

    teleop_device = None
    if not args_cli.auto_smoke:
        cloudxr_env = os.path.expanduser("~/.cloudxr/run/cloudxr.env")
        teleop_device = create_isaac_teleop_device(
            env_cfg.isaac_teleop,
            sim_device=str(uenv.device),
            callbacks={"START": on_start, "STOP": on_stop, "RESET": on_reset},
            cloudxr_env_file=cloudxr_env if os.path.isfile(cloudxr_env) else None,
            auto_launch_cloudxr=False,
            use_kit_xr_bridge=bool(args_cli.xr),
        )
        teleop_device._poll_buttons = lambda: None

    # Initial reset
    uenv.recorder_manager.reset()
    obs, _ = env.reset()

    ik_term = uenv.action_manager.get_term("upper_body_ik")
    live_hand_names = list(getattr(ik_term, "_hand_joint_names", H2_HAND_JOINT_NAMES))
    canonical_idx = {name: i for i, name in enumerate(H2_HAND_JOINT_NAMES)}
    hand_perm = torch.tensor(
        [canonical_idx[name] for name in live_hand_names],
        device=uenv.device,
        dtype=torch.long,
    )
    need_hand_reorder = bool(live_hand_names != list(H2_HAND_JOINT_NAMES))

    open_c_hand_t = torch.as_tensor(
        get_default_open_c_hand_action(),
        device=uenv.device,
        dtype=torch.float32,
    ).unsqueeze(0)[:, hand_perm]

    def _compute_hold_action():
        left_pose_w, right_pose_w = _read_live_flange_poses_env_frame()
        set_h2_teleop_home_poses(
            left_pose_w[0].detach().cpu().numpy(),
            right_pose_w[0].detach().cpu().numpy(),
            reset_pose=True,
        )
        return torch.cat(
            [left_pose_w, right_pose_w, open_c_hand_t.to(device=left_pose_w.device, dtype=left_pose_w.dtype)],
            dim=-1,
        )

    hold_action = _compute_hold_action()
    set_h2_teleop_active(False)
    pop_h2_controller_button_events()
    if teleop_device is not None:
        teleop_device.reset()

    demo_summaries: list[dict] = []
    manifest_path = session_dir / "recording_manifest.json"

    def _write_manifest(status: str = "in_progress") -> None:
        payload = {
            "status": status,
            "created_at": datetime.now().isoformat(),
            "dataset_hdf5": str(hdf5_path),
            "physics_backend": "physx",
            "embodiment": "h2_fixed_pink",
            "task": "lcd_panel_transfer",
            "task_description": arena_env.task.task_description,
            "control_hz": control_hz,
            "control_dt_s": control_dt,
            "live_cameras_recorded": bool(args_cli.live_cameras),
            "upper_body_joint_names": list(H2_UPPER_BODY_JOINT_NAMES),
            "hand_joint_names_live": list(live_hand_names),
            "num_demos_target": int(args_cli.num_demos),
            "num_demos_recorded": len(demo_summaries),
            "demos": demo_summaries,
        }
        manifest_path.write_text(json.dumps(payload, indent=2))

    _write_manifest("started")

    # Automated CI smoke test mode (no headset required): exercises full RecorderManager export pipeline
    if args_cli.auto_smoke:
        print(f"[record-smoke] Running automated HDF5 export self-test -> {hdf5_path}")
        for step_i in range(25):
            stage_tracker["phase"] = 0 if step_i < 10 else (1 if step_i < 18 else 3)
            env.step(hold_action)
        uenv.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
        uenv.recorder_manager.set_success_to_episodes([0], torch.tensor([[True]], dtype=torch.bool, device=uenv.device))
        uenv.recorder_manager.export_episodes([0])
        demo_summaries.append(
            {
                "demo_name": "demo_0",
                "steps": 25,
                "duration_s": round(25 * control_dt, 3),
                "auto_smoke": True,
            }
        )
        _write_manifest("smoke_ok")
        env.close()
        print(f"[record-smoke] Exported {hdf5_path} (demos=1)")
        return

    print(
        f"\n[record] LCD Bimanual HDF5 Recorder Ready (PhysX | {control_hz} Hz | target={args_cli.num_demos} demos)\n"
        f"  Output HDF5 : {hdf5_path}\n"
        f"  Live Cameras: {args_cli.live_cameras} (OFF keeps VR 72 FPS; render 3-cam RGB offline with replay_lcd_h2.sh)\n"
        f"  1. In Isaac Sim click XR -> Start XR\n"
        f"  2. On PICO 4 Ultra connect to https://192.168.99.241:48322/client/ (H.264, 1792x1536, 72 FPS)\n"
        f"  3. Controls: Right [A] = Play/Record | Right [B] = Reset & Discard | [Trigger] = C-Pinch\n"
        f"  4. Auto-Save: Extract LCD from fixture -> Place flat in 15° Tray -> Lift hands >4 cm clear for 0.25 s\n"
    )

    lifecycle = getattr(teleop_device, "_session_lifecycle", None)
    attempt_steps = 0
    success_step_count = 0
    peak_lcd_speed = 0.0
    last_printed_phase = -1
    recorded_count = 0

    def _reset_attempt(reason: str) -> None:
        nonlocal running, should_reset, hold_action, attempt_steps, success_step_count
        nonlocal peak_lcd_speed, last_printed_phase
        running = False
        set_h2_teleop_active(False)
        if lifecycle is not None:
            lifecycle.request_reset(pause=True)
        uenv.recorder_manager.reset()
        env.reset()
        hold_action = _compute_hold_action()
        teleop_device.reset()
        pop_h2_controller_button_events()
        should_reset = False
        attempt_steps = 0
        success_step_count = 0
        peak_lcd_speed = 0.0
        stage_tracker["extracted_seen"] = False
        stage_tracker["phase"] = 0
        last_printed_phase = -1
        print(f"[record] Reset complete ({reason}) | Recorded: {recorded_count}/{args_cli.num_demos} -> press [A] to start next attempt")

    with teleop_device:
        while simulation_app.is_running():
            with torch.inference_mode():
                raw_action = teleop_device.advance()
                btn = pop_h2_controller_button_events()

                if btn["reset_b"]:
                    if success_step_count > 0:
                        print("[record] Ignoring B reset — success already triggered, finishing save...")
                    else:
                        should_reset = True

                if should_reset:
                    _reset_attempt("discarded by operator")
                    uenv.sim.render()
                    continue

                if btn["play_a"] and not running:
                    _activate_play("Button A")
                    if lifecycle is not None:
                        lifecycle.request_start()

                if running and raw_action is not None:
                    action = torch.as_tensor(raw_action, device=hold_action.device, dtype=hold_action.dtype)
                    if action.ndim == 1:
                        action = action.unsqueeze(0)
                    if need_hand_reorder:
                        action = action.clone()
                        action[:, 14:] = action[:, 14:][:, hand_perm]
                    if not torch.isfinite(action).all().item():
                        uenv.sim.render()
                        continue

                    # Evaluate live 4-stage metrics BEFORE env.step so PostStepLcdContractRecorder stamps current phase
                    env.step(action)
                    attempt_steps += 1

                    m = compute_lcd_subtask_metrics(
                        uenv,
                        fixture_pos_xyz=fixture_prod_pos,
                        tray_pos_xyz=tray_pos,
                        tray_yaw_deg=tray_yaw_deg,
                        pocket_floor_z_local=pocket_floor_z,
                    )
                    uenv.update_task_progress()
                    task_complete = bool(uenv.progress_tracker.is_complete()[0].item())

                    if bool(m["extracted"][0].item()):
                        stage_tracker["extracted_seen"] = True
                    lcd_speed = float(m["speed_mps"][0].item())
                    peak_lcd_speed = max(peak_lcd_speed, lcd_speed)

                    if not stage_tracker["extracted_seen"]:
                        phase = 0
                    elif task_complete:
                        phase = 3
                    elif bool(m["placed_in_tray"][0].item()):
                        phase = 2
                    else:
                        phase = 1
                    stage_tracker["phase"] = phase

                    if phase != last_printed_phase:
                        last_printed_phase = phase
                        if phase == 1:
                            print("[record] [Stage A ✓] LCD extracted from fixture -> rotate 90° and place flat into left Tray")
                        elif phase == 2:
                            clr_cm = float(m["min_hand_clearance_m"][0].item()) * 100.0
                            print(f"[record] [Stage C ✓] LCD flat in Tray! Release & lift hands >4 cm clear (now {clr_cm:.1f} cm)")
                        elif phase == 3:
                            print("[record] [Stage D ✓] Hands clear! Holding steady to auto-save...")

                    # Periodically print placement diagnostics when panel is near Tray so operator sees what's missing
                    if phase == 1 and attempt_steps % 60 == 0 and bool(m["in_pocket"][0].item()):
                        print(
                            f"[record]   Near Tray: flat={bool(m['is_flat'][0])} (tilt={float(m['tilt_deg'][0]):.1f}°), "
                            f"aligned={bool(m['is_aligned'][0])} (yaw_err={float(m['yaw_err_deg'][0]):.1f}°), "
                            f"settled={bool(m['is_settled'][0])} (v={lcd_speed:.3f} m/s), "
                            f"hands_clear={bool(m['hands_clear'][0])} ({float(m['min_hand_clearance_m'][0])*100:.1f} cm)"
                        )

                    if task_complete:
                        success_step_count += 1
                        if success_step_count >= args_cli.num_success_steps:
                            uenv.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
                            uenv.recorder_manager.set_success_to_episodes(
                                [0], torch.tensor([[True]], dtype=torch.bool, device=uenv.device)
                            )
                            uenv.recorder_manager.export_episodes([0])
                            demo_idx = recorded_count
                            recorded_count = int(uenv.recorder_manager.exported_successful_episode_count)
                            summary = {
                                "demo_name": f"demo_{demo_idx}",
                                "steps": int(attempt_steps),
                                "duration_s": round(attempt_steps * control_dt, 3),
                                "peak_lcd_speed_mps": round(peak_lcd_speed, 4),
                                "final_tilt_deg": round(float(m["tilt_deg"][0].item()), 2),
                                "final_yaw_err_deg": round(float(m["yaw_err_deg"][0].item()), 2),
                                "final_hand_clearance_cm": round(float(m["min_hand_clearance_m"][0].item()) * 100.0, 2),
                            }
                            demo_summaries.append(summary)
                            _write_manifest("in_progress")
                            print(
                                f"\n[record] *** SAVED demo_{demo_idx} ({recorded_count}/{args_cli.num_demos}) ***\n"
                                f"  steps={summary['steps']} ({summary['duration_s']}s) | "
                                f"tilt={summary['final_tilt_deg']}° | yaw_err={summary['final_yaw_err_deg']}° | "
                                f"hand_clear={summary['final_hand_clearance_cm']} cm | peak_v={summary['peak_lcd_speed_mps']} m/s\n"
                            )
                            if args_cli.num_demos > 0 and recorded_count >= args_cli.num_demos:
                                _write_manifest("completed")
                                print(f"[record] Target reached ({recorded_count} demos)! Dataset saved at:\n  {hdf5_path}")
                                t_end = time.time() + 1.0
                                while time.time() < t_end and simulation_app.is_running():
                                    uenv.sim.render()
                                break
                            _reset_attempt(f"demo_{demo_idx} saved")
                    else:
                        success_step_count = 0

                    if attempt_steps >= max_steps_per_attempt:
                        _reset_attempt(f"attempt timed out after {args_cli.episode_length_s:.0f}s")
                else:
                    uenv.sim.render()

    _write_manifest("completed" if recorded_count > 0 else "stopped_empty")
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
