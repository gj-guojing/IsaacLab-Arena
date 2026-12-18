#!/usr/bin/env python3
# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Interactive PICO 4 Ultra (Isaac Capture) continuous teleop runner for lcd_panel_transfer.

Controller shortcuts:
  - Right A: Play (pure Play — aligns current controller poses to robot wrists and starts continuous tracking)
  - Right B: Reset (resets LCD workstation & robot to tucked ready pose, waiting for A / Play)
  - Trigger: Proportional zero-interference C-shape opposing pinch [0.0 .. 1.0]
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Interactive PICO 4 Ultra continuous teleop for LCD panel + H2 Plus.")
parser.add_argument(
    "--physics",
    choices=("physx", "newton"),
    default="physx",
    help="Physics backend: default PhysX or Newton (MuJoCo-Warp).",
)
parser.add_argument("--enable_cameras", action="store_true", help="Enable 3-camera RGB rendering (ego_head + wrists).")
parser.add_argument("--episode_length_s", type=float, default=60.0, help="Episode duration in seconds.")
parser.add_argument("--smoke_steps", type=int, default=0, help="If >0, run N steps and exit (for automated smoke test).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


def main() -> None:
    import torch
    from isaaclab_teleop import create_isaac_teleop_device
    from isaaclab_arena.embodiments.h2.h2_fixed_base import (
        H2_HAND_JOINT_NAMES,
        apply_h2_newton_contact_tuning,
        configure_h2_newton_contacts,
    )
    from isaaclab_arena.embodiments.h2.h2_teleop import (
        get_default_open_c_hand_action,
        pop_h2_controller_button_events,
        set_h2_teleop_active,
        set_h2_teleop_home_poses,
    )
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder, ArenaEnvBuilderCfg
    from isaaclab_arena_environments.cli import ensure_environments_registered
    from isaaclab_arena_environments.lcd_panel_transfer_environment import (
        LcdPanelTransferEnvironment,
        LcdPanelTransferEnvironmentCfg,
    )

    ensure_environments_registered()
    arena_env = LcdPanelTransferEnvironment().build(
        LcdPanelTransferEnvironmentCfg(
            embodiment="h2_fixed_pink",
            teleop_device="openxr",
            enable_cameras=args_cli.enable_cameras,
            episode_length_s=args_cli.episode_length_s,
        )
    )
    builder = ArenaEnvBuilder(
        arena_env,
        ArenaEnvBuilderCfg(num_envs=1, presets=args_cli.physics),
    )
    env_cfg, env_kwargs = builder.build_env_cfg()
    if args_cli.physics == "newton":
        configure_h2_newton_contacts(env_cfg)
    env, env_cfg = builder.make_registered_and_return_cfg(env_cfg=env_cfg, env_kwargs=env_kwargs)
    if args_cli.physics == "newton":
        tuned = apply_h2_newton_contact_tuning()
        print(f"[teleop] Newton stiff thin-plate contact tuning applied={tuned}")

    running = False
    should_reset = False

    def _read_live_flange_poses_env_frame():
        robot = env.unwrapped.scene["robot"]
        env_origin = env.unwrapped.scene.env_origins  # (1, 3)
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
        print(f"[teleop] PLAY ({source}) -> continuous 1:1 arm tracking active (Trigger = C-pinch, B = Reset)")

    def _pause_teleop(source: str) -> None:
        nonlocal running
        if not running:
            return
        running = False
        set_h2_teleop_active(False)
        print(f"[teleop] PAUSED ({source}) -> press A (or XR Play) to resume")

    def on_start():
        _activate_play("XR panel START")

    def on_stop():
        _pause_teleop("XR panel STOP")

    def on_reset():
        nonlocal should_reset
        should_reset = True
        print("[teleop] RESET (XR panel) -> resetting LCD scene")

    cloudxr_env = os.path.expanduser("~/.cloudxr/run/cloudxr.env")
    teleop_device = create_isaac_teleop_device(
        env_cfg.isaac_teleop,
        sim_device=str(env.unwrapped.device),
        callbacks={"START": on_start, "STOP": on_stop, "RESET": on_reset},
        cloudxr_env_file=cloudxr_env if os.path.isfile(cloudxr_env) else None,
        auto_launch_cloudxr=False,
        use_kit_xr_bridge=bool(args_cli.xr),
    )
    # Disable IsaacTeleopDevice's built-in Right-A anchor-rotation toggle so Right-A is dedicated to Play
    teleop_device._poll_buttons = lambda: None

    obs, _ = env.reset()

    # PinkInverseKinematicsAction resolves hand_joint_names in the live physics backend's native order:
    # PhysX uses breadth-first (interleaved L/R), whereas Newton/MuJoCo-Warp uses depth-first (per-finger).
    # Build a 44-D permutation from H2_HAND_JOINT_NAMES (retargeter output) -> live action term order.
    ik_term = env.unwrapped.action_manager.get_term("upper_body_ik")
    live_hand_names = list(getattr(ik_term, "_hand_joint_names", H2_HAND_JOINT_NAMES))
    canonical_idx = {name: i for i, name in enumerate(H2_HAND_JOINT_NAMES)}
    hand_perm = torch.tensor(
        [canonical_idx[name] for name in live_hand_names],
        device=env.unwrapped.device,
        dtype=torch.long,
    )
    need_hand_reorder = bool(live_hand_names != list(H2_HAND_JOINT_NAMES))

    open_c_hand_t = torch.as_tensor(
        get_default_open_c_hand_action(),
        device=env.unwrapped.device,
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
    teleop_device.reset()
    print(
        f"[teleop] LCD + Locked-Pelvis / Free-Waist H2 ready (physics={args_cli.physics}).\n"
        "  1. In Isaac Sim click XR -> Start XR\n"
        "  2. On PICO 4 Ultra connect to https://192.168.99.241:48322/client/ (H.264, 1792x1536, 72 FPS)\n"
        "  3. Controller shortcuts: Right [A] = Play | Right [B] = Reset | [Trigger] = C-Pinch"
    )

    lifecycle = getattr(teleop_device, "_session_lifecycle", None)
    steps = 0
    with teleop_device:
        while simulation_app.is_running():
            with torch.inference_mode():
                raw_action = teleop_device.advance()
                btn = pop_h2_controller_button_events()

                if btn["reset_b"]:
                    should_reset = True
                    if lifecycle is not None:
                        lifecycle.request_reset(pause=True)
                    print("[teleop] Button B (Reset) -> resetting LCD scene to ready pose (press A to Play)")

                if should_reset:
                    running = False
                    set_h2_teleop_active(False)
                    obs, _ = env.reset()
                    hold_action = _compute_hold_action()
                    teleop_device.reset()
                    pop_h2_controller_button_events()
                    should_reset = False
                    env.unwrapped.sim.render()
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
                        env.unwrapped.sim.render()
                        continue
                    obs, _, terminated, truncated, _ = env.step(action)
                    steps += 1
                    if args_cli.smoke_steps > 0 and steps >= args_cli.smoke_steps:
                        print(f"[teleop] Smoke test completed ({steps} steps).")
                        break
                    if bool(terminated.any().item()) or bool(truncated.any().item()):
                        print(
                            f"[teleop] Episode ended (success={bool(terminated.any().item())}, "
                            f"timeout={bool(truncated.any().item())}) -> resetting scene (press A to Play next)"
                        )
                        running = False
                        set_h2_teleop_active(False)
                        if lifecycle is not None:
                            lifecycle.request_reset(pause=True)
                        obs, _ = env.reset()
                        hold_action = _compute_hold_action()
                        teleop_device.reset()
                        pop_h2_controller_button_events()
                else:
                    env.unwrapped.sim.render()
                    if args_cli.smoke_steps > 0:
                        obs, _, _, _, _ = env.step(hold_action)
                        steps += 1
                        if steps >= args_cli.smoke_steps:
                            print(f"[teleop] Smoke test completed ({steps} steps).")
                            break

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
