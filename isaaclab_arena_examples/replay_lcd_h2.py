#!/usr/bin/env python3
# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Strict offline replay, 4-stage physical verification, and 3-camera H.264 renderer for LCD HDF5 demos.

Supports two verification modes:
  1. ``--mode action``: Resets each demo to ``initial_state`` and replays recorded actions strictly
     through live PhysX (zero state teleporting) to verify physical reproducibility & 4-stage success.
     Supports ``--action_source pink`` (58-D recorded Pink IK actions) or ``--action_source joint``
     (61-D recorded upper-body joint targets via ``h2_fixed_joint``).
  2. ``--mode state``: Restores exact recorded ``states`` frame-by-frame to render pixel-accurate
     16:9 3-camera RGB (``ego_head``, ``left_wrist``, ``right_wrist``), write H.264 short-GOP
     inspection videos with HUD overlay, and optionally export a 30 Hz rendered HDF5 for LeRobot v3.0.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Strict replay & 3-camera H.264 renderer for LCD HDF5 demos.")
parser.add_argument("--dataset_file", type=str, required=True, help="Path to recorded source.hdf5.")
parser.add_argument(
    "--mode",
    choices=("action", "state"),
    default="action",
    help="Replay mode: 'action' (closed-loop PhysX verification) or 'state' (exact state + 3-cam RGB render).",
)
parser.add_argument(
    "--action_source",
    choices=("pink", "joint"),
    default="pink",
    help="For --mode action: replay 58-D 'pink' actions or 61-D 'joint' targets (h2_fixed_joint).",
)
parser.add_argument(
    "--demos",
    type=str,
    default="",
    help="Optional comma-separated demo names to replay (e.g. demo_0,demo_1). Default: all demos.",
)
parser.add_argument(
    "--render_cameras",
    action="store_true",
    help="Enable 3-camera RGB rendering (ego_head + left_wrist + right_wrist) and save H.264 preview MP4.",
)
parser.add_argument(
    "--save_rendered_hdf5",
    type=str,
    default=None,
    help="Optional path to save rendered 3-camera RGB + contract observations HDF5 (for LeRobot v3.0 export).",
)
parser.add_argument(
    "--video_dir",
    type=str,
    default=None,
    help="Directory to write H.264 preview MP4s (default: <dataset_dir>/preview_videos).",
)
parser.add_argument(
    "--stride",
    type=int,
    default=2,
    help="Frame stride for rendered RGB/video output (default 2: 60 Hz -> 30 Hz).",
)
parser.add_argument(
    "--randomize_lighting",
    action="store_true",
    help="Apply subtle per-episode DomeLight intensity & color-temperature randomization during camera rendering.",
)
parser.add_argument(
    "--lighting_seed",
    type=int,
    default=42,
    help="Random seed for --randomize_lighting.",
)
parser.add_argument(
    "--strict",
    action="store_true",
    help="Exit non-zero if any replayed demo fails 4-stage physical success or has NaN/drop.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.render_cameras or args_cli.save_rendered_hdf5:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


def _h5_group_to_nested_tensors(group, device, step_idx: int | None = None) -> dict:
    """Recursively convert an h5py.Group (initial_state or states[t]) into Isaac Lab scene state dict."""
    import h5py
    import torch

    out = {}
    for k, item in group.items():
        if isinstance(item, h5py.Group):
            out[k] = _h5_group_to_nested_tensors(item, device, step_idx=step_idx)
        else:
            arr = item[step_idx] if step_idx is not None else item[()]
            t = torch.as_tensor(arr, device=device, dtype=torch.float32)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            out[k] = t
    return out


def _compose_3cam_hud_frame(ego_rgb, left_rgb, right_rgb, hud_lines: list[str]):
    """Compose a 1280x540 3-camera strip (ego_head top-left/wide + wrists right) with crisp HUD text."""
    import numpy as np
    from PIL import Image, ImageDraw

    # ego_head: 640x360; left_wrist & right_wrist: each 320x180 stacked on right -> total 960x360 (+ 56px HUD bar)
    ego_im = Image.fromarray(ego_rgb).resize((640, 360), Image.BILINEAR)
    lw_im = Image.fromarray(left_rgb).resize((320, 180), Image.BILINEAR)
    rw_im = Image.fromarray(right_rgb).resize((320, 180), Image.BILINEAR)

    canvas = Image.new("RGB", (960, 416), (18, 20, 24))
    canvas.paste(ego_im, (0, 56))
    canvas.paste(lw_im, (640, 56))
    canvas.paste(rw_im, (640, 236))

    draw = ImageDraw.Draw(canvas)
    y = 6
    for line in hud_lines[:2]:
        draw.text((12, y), line, fill=(235, 245, 255))
        y += 22
    draw.rectangle([(642, 58), (748, 76)], fill=(0, 0, 0))
    draw.text((646, 60), "left_wrist", fill=(140, 255, 160))
    draw.rectangle([(642, 238), (754, 256)], fill=(0, 0, 0))
    draw.text((646, 240), "right_wrist", fill=(140, 220, 255))
    return np.asarray(canvas, dtype=np.uint8)


def _encode_h264_mp4(frames_rgb: list, out_path: Path, fps: int = 30, gop: int = 15) -> bool:
    """Encode RGB frames into H.264 yuv420p short-GOP MP4 via ffmpeg (torchcodec/GR00T compatible)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or not frames_rgb:
        return False
    h, w, _ = frames_rgb[0].shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(gop),
        "-crf",
        "20",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames_rgb:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr is not None else b""
    proc.wait()
    if proc.returncode != 0:
        print(f"[replay] ffmpeg failed ({proc.returncode}): {err.decode(errors='ignore')[:300]}")
        return False
    return True


def main() -> int:
    import h5py
    import numpy as np
    import torch

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder, ArenaEnvBuilderCfg
    from isaaclab_arena_environments.cli import ensure_environments_registered
    from isaaclab_arena_environments.lcd_panel.lcd_assets import (
        compute_lcd_tray_pose,
        compute_product_on_fixture_pose,
        load_lcd_specs,
    )
    from isaaclab.managers import SceneEntityCfg
    from isaaclab_arena.embodiments.h2.h2_fixed_base import (
        H2_UPPER_BODY_JOINT_NAMES,
        get_eef_pos_pelvis_frame,
        get_eef_quat_pelvis_frame,
        get_link_pose_w,
    )
    from isaaclab_arena_environments.lcd_panel.lcd_pick_place_task import compute_lcd_subtask_metrics
    from isaaclab_arena_environments.lcd_panel_transfer_environment import (
        LcdPanelTransferEnvironment,
        LcdPanelTransferEnvironmentCfg,
    )

    def _quat_xyzw_to_rot6d(quat_xyzw: torch.Tensor) -> torch.Tensor:
        qx, qy, qz, qw = quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2], quat_xyzw[:, 3]
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r10 = 2.0 * (qx * qy + qw * qz)
        r20 = 2.0 * (qx * qz - qw * qy)
        r01 = 2.0 * (qx * qy - qw * qz)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r21 = 2.0 * (qy * qz + qw * qx)
        return torch.stack([r00, r10, r20, r01, r11, r21], dim=-1)

    dataset_path = Path(args_cli.dataset_file).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    use_cameras = bool(args_cli.render_cameras or args_cli.save_rendered_hdf5)
    embodiment = "h2_fixed_joint" if (args_cli.mode == "action" and args_cli.action_source == "joint") else "h2_fixed_pink"

    ensure_environments_registered()
    specs = load_lcd_specs()
    fixture_prod_pos = compute_product_on_fixture_pose(specs).position_xyz
    tray_pos, tray_yaw_deg, _ = compute_lcd_tray_pose(specs)
    pocket_floor_z = float(specs["tray"]["pocket_floor_z_local_m"])

    arena_env = LcdPanelTransferEnvironment().build(
        LcdPanelTransferEnvironmentCfg(
            embodiment=embodiment,
            teleop_device=None,
            enable_cameras=use_cameras,
            episode_length_s=300.0,
        )
    )
    builder = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg(num_envs=1, presets="physx"))
    env_cfg, env_kwargs = builder.build_env_cfg()
    env_cfg.terminations.success = None
    env_cfg.terminations.time_out = None
    # Disable Arena's episode metric recorders during offline replay (SuccessRateMetric expects 'success' term)
    env_cfg.recorders = None
    if args_cli.mode == "state":
        # Tiny dt so a single sim.step(render=True) flushes PhysX GPU transforms into Fabric for RTX cameras
        # with < 0.05 mm motion while preserving exact recorded state poses.
        env_cfg.sim.dt = 1.0 / 10000.0
        env_cfg.sim.render_interval = 1
    env, _ = builder.make_registered_and_return_cfg(env_cfg=env_cfg, env_kwargs=env_kwargs)
    uenv = env.unwrapped
    robot_cfg = SceneEntityCfg("robot")
    upper_joint_ids, _ = uenv.scene["robot"].find_joints(H2_UPPER_BODY_JOINT_NAMES, preserve_order=True)

    # Recorded demo control rate is 60 Hz (dt=1/120, decimation=2)
    control_hz = 60 if args_cli.mode == "state" else int(round(1.0 / float(uenv.step_dt)))
    out_fps = max(1, control_hz // max(1, int(args_cli.stride)))
    video_dir = Path(args_cli.video_dir).expanduser().resolve() if args_cli.video_dir else (dataset_path.parent / "preview_videos")
    rendered_h5 = None
    if args_cli.save_rendered_hdf5:
        out_h5_path = Path(args_cli.save_rendered_hdf5).expanduser().resolve()
        out_h5_path.parent.mkdir(parents=True, exist_ok=True)
        rendered_h5 = h5py.File(out_h5_path, "w")
        rendered_h5.attrs["source_hdf5"] = str(dataset_path)
        rendered_h5.attrs["fps"] = out_fps
        rendered_h5.attrs["stride"] = int(args_cli.stride)
        rendered_h5.attrs["task_description"] = arena_env.task.task_description
        rendered_h5.create_group("data")

    results: list[dict] = []
    all_passed = True

    with h5py.File(dataset_path, "r") as f:
        data_grp = f["data"]
        all_demo_names = sorted(data_grp.keys(), key=lambda s: int(s.split("_")[-1]) if s.split("_")[-1].isdigit() else s)
        if args_cli.demos:
            wanted = {x.strip() for x in args_cli.demos.split(",") if x.strip()}
            demo_names = [d for d in all_demo_names if d in wanted]
        else:
            demo_names = all_demo_names

        print(f"[replay] Dataset={dataset_path} | mode={args_cli.mode} ({embodiment}) | demos={len(demo_names)} | cameras={use_cameras}")

        light_rng = np.random.default_rng(args_cli.lighting_seed)
        dome_light_prim = None
        if args_cli.randomize_lighting and use_cameras:
            import omni.usd

            stage = omni.usd.get_context().get_stage()
            dome_light_prim = stage.GetPrimAtPath("/World/LcdFillLight")
            if not dome_light_prim.IsValid():
                dome_light_prim = None

        for demo_name in demo_names:
            if dome_light_prim is not None:
                from pxr import Gf, UsdLux

                dl = UsdLux.DomeLight(dome_light_prim)
                intensity = float(light_rng.uniform(260.0, 650.0))
                # Subtle industrial warm/neutral/cool white tint
                r_c = float(light_rng.uniform(0.90, 1.00))
                g_c = float(light_rng.uniform(0.92, 1.00))
                b_c = float(light_rng.uniform(0.90, 1.00))
                dl.GetIntensityAttr().Set(intensity)
                dl.GetColorAttr().Set(Gf.Vec3f(r_c, g_c, b_c))

            dg = data_grp[demo_name]
            actions_np = dg["actions"][()]
            num_steps = int(actions_np.shape[0])
            has_states = "states" in dg
            has_contract = "lcd_contract" in dg

            env.reset()
            if "initial_state" in dg:
                init_state = _h5_group_to_nested_tensors(dg["initial_state"], uenv.device)
                uenv.scene.reset_to(init_state, env_ids=torch.tensor([0], device=uenv.device), is_relative=True)
                uenv.scene.write_data_to_sim()
                uenv.sim.forward()
                uenv.scene.update(dt=0.0)
                if uenv.progress_tracker is not None:
                    uenv.progress_tracker.reset(torch.tensor([0], device=uenv.device))

            hud_frames = []
            rgb_ego_list, rgb_lw_list, rgb_rw_list = [], [], []
            kept_indices = []
            fresh_obs: dict[str, list[np.ndarray]] = {
                "robot_joint_pos": [],
                "robot_joint_vel": [],
                "upper_body_joint_pos": [],
                "left_eef_pos": [],
                "left_eef_quat": [],
                "right_eef_pos": [],
                "right_eef_quat": [],
                "head_cam_pose_w": [],
                "left_flange_pose_w": [],
                "right_flange_pose_w": [],
            }
            fresh_contract: dict[str, list[np.ndarray]] = {
                "upper_body_joint_pos": [],
                "upper_body_joint_vel": [],
                "left_eef_rot6d_pelvis": [],
                "right_eef_rot6d_pelvis": [],
                "lcd_pose_env": [],
            }
            max_lcd_speed = 0.0
            extracted_seen = False
            any_nan = False
            final_complete = False
            last_metrics = {}

            joint_targets_np = dg["lcd_contract"]["upper_body_joint_target"][()] if (has_contract and "upper_body_joint_target" in dg["lcd_contract"]) else None

            for t in range(num_steps):
                if args_cli.mode == "action":
                    if args_cli.action_source == "joint":
                        if joint_targets_np is None:
                            raise RuntimeError(f"{demo_name} missing lcd_contract/upper_body_joint_target for --action_source joint")
                        act = torch.as_tensor(joint_targets_np[t], device=uenv.device, dtype=torch.float32).unsqueeze(0)
                    else:
                        act = torch.as_tensor(actions_np[t], device=uenv.device, dtype=torch.float32).unsqueeze(0)
                    env.step(act)
                else:
                    if not has_states:
                        raise RuntimeError(f"{demo_name} missing 'states' group for --mode state replay")
                    st = _h5_group_to_nested_tensors(dg["states"], uenv.device, step_idx=t)
                    uenv.scene.reset_to(st, env_ids=torch.tensor([0], device=uenv.device), is_relative=True)
                    if "articulation" in st and "robot" in st["articulation"] and "joint_position" in st["articulation"]["robot"]:
                        uenv.scene["robot"].set_joint_position_target(st["articulation"]["robot"]["joint_position"])
                    uenv.scene.write_data_to_sim()
                    if use_cameras and (t % max(1, int(args_cli.stride)) == 0):
                        uenv.sim.step(render=True)
                        uenv.scene.update(dt=float(uenv.physics_dt))
                        for cam_name in ("ego_head", "left_wrist", "right_wrist"):
                            uenv.scene[cam_name].update(dt=float(uenv.physics_dt), force_recompute=True)
                    else:
                        uenv.sim.forward()
                        uenv.scene.update(dt=float(uenv.physics_dt))

                robot = uenv.scene["robot"]
                prod = uenv.scene["lcd_product"]
                if not (torch.isfinite(robot.data.joint_pos).all().item() and torch.isfinite(prod.data.root_pos_w).all().item()):
                    any_nan = True
                    break

                if t == 0:
                    p0 = (prod.data.root_pos_w[0] - uenv.scene.env_origins[0]).detach().cpu().numpy()
                    ep_fixture_prod_pos = (float(p0[0]), float(p0[1]), float(p0[2]))

                m = compute_lcd_subtask_metrics(
                    uenv,
                    fixture_pos_xyz=ep_fixture_prod_pos,
                    tray_pos_xyz=None,  # tracks live randomized lcd_tray pose automatically
                    tray_yaw_deg=tray_yaw_deg,
                    pocket_floor_z_local=pocket_floor_z,
                )
                if bool(m["extracted"][0].item()):
                    extracted_seen = True
                if args_cli.mode == "action":
                    uenv.update_task_progress()
                    complete = bool(uenv.progress_tracker.is_complete()[0].item())
                else:
                    # In state-replay mode env.step() is not called, so evaluate sequential stages directly
                    complete = bool(extracted_seen and bool(m["placed_and_clear"][0].item()))
                spd = float(m["speed_mps"][0].item())
                max_lcd_speed = max(max_lcd_speed, spd)
                final_complete = complete
                last_metrics = {
                    "tilt_deg": round(float(m["tilt_deg"][0].item()), 2),
                    "yaw_err_deg": round(float(m["yaw_err_deg"][0].item()), 2),
                    "speed_mps": round(spd, 4),
                    "hand_clearance_cm": round(float(m["min_hand_clearance_m"][0].item()) * 100.0, 2),
                    "in_pocket": bool(m["in_pocket"][0].item()),
                    "hands_clear": bool(m["hands_clear"][0].item()),
                }

                if use_cameras and (t % max(1, int(args_cli.stride)) == 0):
                    ego = uenv.scene["ego_head"].data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
                    lw = uenv.scene["left_wrist"].data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
                    rw = uenv.scene["right_wrist"].data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
                    if ego.dtype != np.uint8:
                        ego = np.clip(ego * 255.0, 0, 255).astype(np.uint8)
                        lw = np.clip(lw * 255.0, 0, 255).astype(np.uint8)
                        rw = np.clip(rw * 255.0, 0, 255).astype(np.uint8)

                    if args_cli.render_cameras:
                        stage_txt = (
                            "D:COMPLETE" if complete else (
                                "C:IN_TRAY" if bool(m["placed_in_tray"][0].item()) else (
                                    "B:TRANSPORT" if extracted_seen else "A:APPROACH"
                                )
                            )
                        )
                        hud_lines = [
                            f"{demo_name} | mode={args_cli.mode} | frame={t+1}/{num_steps} | stage={stage_txt}",
                            f"tilt={last_metrics['tilt_deg']:.1f}deg  yaw_err={last_metrics['yaw_err_deg']:.1f}deg  "
                            f"v={last_metrics['speed_mps']:.3f}m/s  hand_clr={last_metrics['hand_clearance_cm']:.1f}cm",
                        ]
                        hud_frames.append(_compose_3cam_hud_frame(ego, lw, rw, hud_lines))

                    if rendered_h5 is not None:
                        rgb_ego_list.append(ego)
                        rgb_lw_list.append(lw)
                        rgb_rw_list.append(rw)
                        kept_indices.append(t)

                        robot = uenv.scene["robot"]
                        product = uenv.scene["lcd_product"]
                        env_origins = uenv.scene.env_origins
                        q_pos = robot.data.joint_pos[0].detach().cpu().numpy()
                        q_vel = robot.data.joint_vel[0].detach().cpu().numpy()
                        uq_pos = robot.data.joint_pos[0, upper_joint_ids].detach().cpu().numpy()
                        uq_vel = robot.data.joint_vel[0, upper_joint_ids].detach().cpu().numpy()
                        lp = get_eef_pos_pelvis_frame(uenv, robot_cfg, "left_hand_flange")
                        lq = get_eef_quat_pelvis_frame(uenv, robot_cfg, "left_hand_flange")
                        rp = get_eef_pos_pelvis_frame(uenv, robot_cfg, "right_hand_flange")
                        rq = get_eef_quat_pelvis_frame(uenv, robot_cfg, "right_hand_flange")
                        l_9d = torch.cat([lp, _quat_xyzw_to_rot6d(lq)], dim=-1)[0].detach().cpu().numpy()
                        r_9d = torch.cat([rp, _quat_xyzw_to_rot6d(rq)], dim=-1)[0].detach().cpu().numpy()
                        head_p = get_link_pose_w(uenv, robot_cfg, "torso_link")[0].detach().cpu().numpy()
                        lf_p = get_link_pose_w(uenv, robot_cfg, "left_hand_flange")[0].detach().cpu().numpy()
                        rf_p = get_link_pose_w(uenv, robot_cfg, "right_hand_flange")[0].detach().cpu().numpy()
                        lcd_p = torch.cat([product.data.root_pos_w - env_origins, product.data.root_quat_w], dim=-1)[0].detach().cpu().numpy()

                        fresh_obs["robot_joint_pos"].append(q_pos)
                        fresh_obs["robot_joint_vel"].append(q_vel)
                        fresh_obs["upper_body_joint_pos"].append(uq_pos)
                        fresh_obs["left_eef_pos"].append(lp[0].detach().cpu().numpy())
                        fresh_obs["left_eef_quat"].append(lq[0].detach().cpu().numpy())
                        fresh_obs["right_eef_pos"].append(rp[0].detach().cpu().numpy())
                        fresh_obs["right_eef_quat"].append(rq[0].detach().cpu().numpy())
                        fresh_obs["head_cam_pose_w"].append(head_p)
                        fresh_obs["left_flange_pose_w"].append(lf_p)
                        fresh_obs["right_flange_pose_w"].append(rf_p)

                        fresh_contract["upper_body_joint_pos"].append(uq_pos)
                        fresh_contract["upper_body_joint_vel"].append(uq_vel)
                        fresh_contract["left_eef_rot6d_pelvis"].append(l_9d)
                        fresh_contract["right_eef_rot6d_pelvis"].append(r_9d)
                        fresh_contract["lcd_pose_env"].append(lcd_p)

            # Save H.264 preview video if requested
            video_saved = None
            if args_cli.render_cameras and hud_frames:
                mp4_path = video_dir / f"{demo_name}_{args_cli.mode}_3cam.mp4"
                if _encode_h264_mp4(hud_frames, mp4_path, fps=out_fps, gop=15):
                    video_saved = str(mp4_path)

            # Save rendered 3-camera RGB + aligned contract signals to output HDF5 if requested
            if rendered_h5 is not None and kept_indices:
                idx = np.asarray(kept_indices, dtype=np.int64)
                out_dg = rendered_h5["data"].create_group(demo_name)
                out_dg.attrs["num_samples"] = len(idx)
                out_dg.attrs["source_num_samples"] = num_steps
                out_dg.attrs["success"] = bool(final_complete and not any_nan)
                out_dg.create_dataset("actions", data=actions_np[idx])
                img_grp = out_dg.create_group("images")
                img_grp.create_dataset("ego_head", data=np.stack(rgb_ego_list, axis=0), compression="gzip", compression_opts=4)
                img_grp.create_dataset("left_wrist", data=np.stack(rgb_lw_list, axis=0), compression="gzip", compression_opts=4)
                img_grp.create_dataset("right_wrist", data=np.stack(rgb_rw_list, axis=0), compression="gzip", compression_opts=4)
                obs_out = out_dg.create_group("obs")
                obs_out.create_dataset("actions", data=actions_np[idx])
                for k, arr_list in fresh_obs.items():
                    obs_out.create_dataset(k, data=np.stack(arr_list, axis=0))
                con_out = out_dg.create_group("lcd_contract")
                for k, arr_list in fresh_contract.items():
                    con_out.create_dataset(k, data=np.stack(arr_list, axis=0))
                if has_contract:
                    for k in ("upper_body_joint_target", "subtask_phase"):
                        if k in dg["lcd_contract"]:
                            con_out.create_dataset(k, data=dg["lcd_contract"][k][()][idx])

            demo_passed = bool(final_complete and not any_nan)
            if not demo_passed:
                all_passed = False
            rec = {
                "demo_name": demo_name,
                "steps": num_steps,
                "mode": args_cli.mode,
                "action_source": args_cli.action_source if args_cli.mode == "action" else None,
                "extracted_seen": extracted_seen,
                "success": demo_passed,
                "any_nan": any_nan,
                "peak_lcd_speed_mps": round(max_lcd_speed, 4),
                "final_metrics": last_metrics,
                "preview_video": video_saved,
            }
            results.append(rec)
            print(
                f"[replay] {demo_name} ({num_steps} steps): success={demo_passed} | extracted={extracted_seen} | "
                f"nan={any_nan} | peak_v={rec['peak_lcd_speed_mps']} m/s | final={last_metrics}"
                + (f" | video={video_saved}" if video_saved else "")
            )

    if rendered_h5 is not None:
        rendered_h5.close()

    report_path = dataset_path.parent / f"replay_{args_cli.mode}_report.json"
    report = {
        "dataset_file": str(dataset_path),
        "mode": args_cli.mode,
        "embodiment": embodiment,
        "total_demos": len(results),
        "passed_demos": sum(1 for r in results if r["success"]),
        "all_passed": all_passed,
        "demos": results,
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[replay] Summary: {report['passed_demos']}/{report['total_demos']} passed -> {report_path}")

    env.close()
    if args_cli.strict and not all_passed:
        return 2
    return 0


if __name__ == "__main__":
    rc = 0
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        simulation_app.close()
    if rc != 0:
        os._exit(rc)
    sys.exit(0)
