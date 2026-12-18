#!/usr/bin/env python3
# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Cross-machine closed-loop GR00T N1.7 policy evaluator for lcd_panel_transfer (H2 Plus + Sharpa 22-DoF).

Connects over ZMQ (via SSH tunnel localhost:5555 -> cloud 2xH20 GR00T server) and evaluates a
trained 61-D joint policy across unseen randomized Fixture + Tray layouts with:
  - 3 live 16:9 640x360 cameras (ego_head + left_wrist + right_wrist)
  - Exact 4-stage physical verification (zero physics cheating)
  - Per-stage metrics (Stage A extract, Stage C flat in Tray, Stage D hands clear)
  - Optional H.264 3-camera HUD evaluation videos saved per episode
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate GR00T N1.7 policy closed-loop on unseen randomized LCD layouts.")
parser.add_argument("--host", type=str, default="127.0.0.1", help="GR00T ZMQ policy server host (via SSH tunnel).")
parser.add_argument("--port", type=int, default=5555, help="GR00T ZMQ policy server port.")
parser.add_argument("--num_episodes", type=int, default=20, help="Number of unseen randomized evaluation episodes.")
parser.add_argument("--eval_seed", type=int, default=9001, help="Held-out random seed (disjoint from training seeds).")
parser.add_argument("--action_chunk_length", type=int, default=8, help="Number of 30 Hz predicted steps executed per query.")
parser.add_argument("--max_policy_steps", type=int, default=260, help="Max 30 Hz policy steps (~8.7 s, ~1.7x demo length).")
parser.add_argument("--num_success_steps", type=int, default=8, help="Consecutive 30 Hz steps with 4-stage success (~0.27 s).")
parser.add_argument("--include_nominal_first", action="store_true", help="Make episode 0 the nominal layout before randomized ones.")
parser.add_argument("--fix_dx", type=float, nargs=2, default=[-0.03, 0.07])
parser.add_argument("--fix_dy", type=float, nargs=2, default=[-0.08, 0.02])
parser.add_argument("--fix_dyaw", type=float, nargs=2, default=[-8.0, 8.0])
parser.add_argument("--tray_dx", type=float, nargs=2, default=[-0.01, 0.05])
parser.add_argument("--tray_dy", type=float, nargs=2, default=[-0.02, 0.06])
parser.add_argument("--tray_dyaw", type=float, nargs=2, default=[-12.0, 12.0])
parser.add_argument("--min_clearance_m", type=float, default=0.075)
parser.add_argument("--output_dir", type=str, required=True, help="Directory to write eval_report.json and videos.")
parser.add_argument("--save_videos", action="store_true", help="Save 3-camera HUD H.264 MP4s for each episode.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


def _make_hud_frame(ego: np.ndarray, lw: np.ndarray, rw: np.ndarray, lines: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw

    h, w = ego.shape[:2]
    hw_h, hw_w = h // 2, w // 2
    lw_r = np.asarray(Image.fromarray(lw).resize((hw_w, hw_h), Image.BILINEAR))
    rw_r = np.asarray(Image.fromarray(rw).resize((hw_w, hw_h), Image.BILINEAR))
    right_col = np.concatenate([lw_r, rw_r], axis=0)
    body = np.concatenate([ego, right_col], axis=1)
    header_h = 56
    canvas = np.full((h + header_h, w + hw_w, 3), 18, dtype=np.uint8)
    canvas[header_h:, :, :] = body
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    for i, txt in enumerate(lines[:2]):
        draw.text((12, 8 + i * 24), txt, fill=(235, 240, 245))
    draw.rectangle([w + 6, header_h + 6, w + 105, header_h + 24], fill=(0, 0, 0))
    draw.text((w + 10, header_h + 8), "left_wrist", fill=(140, 230, 160))
    draw.rectangle([w + 6, header_h + hw_h + 6, w + 115, header_h + hw_h + 24], fill=(0, 0, 0))
    draw.text((w + 10, header_h + hw_h + 8), "right_wrist", fill=(140, 200, 255))
    return np.asarray(img)


def _encode_h264(frames: list[np.ndarray], out_path: Path, fps: int = 30) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-g", "15", "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}: {err}")


def main() -> None:
    import math
    import torch

    # Make GR00T PolicyClient importable from local Isaac-GR00T checkout if not already in venv
    groot_repo = Path("/home/guojing/GitRepo/Isaac-GR00T")
    if groot_repo.is_dir() and str(groot_repo) not in sys.path:
        sys.path.insert(0, str(groot_repo))
    from gr00t.policy.server_client import PolicyClient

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

    # Exact grouped policy joint ordering matching export_lcd_lerobot.py
    waist_j = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    l_arm_j = [j for j in H2_UPPER_BODY_JOINT_NAMES if j.startswith("left_") and any(k in j for k in ("shoulder", "elbow", "wrist"))]
    r_arm_j = [j for j in H2_UPPER_BODY_JOINT_NAMES if j.startswith("right_") and any(k in j for k in ("shoulder", "elbow", "wrist"))]
    l_hand_j = [j for j in H2_UPPER_BODY_JOINT_NAMES if j.startswith("left_") and j not in l_arm_j]
    r_hand_j = [j for j in H2_UPPER_BODY_JOINT_NAMES if j.startswith("right_") and j not in r_arm_j]
    policy_joints = waist_j + l_arm_j + r_arm_j + l_hand_j + r_hand_j
    assert len(policy_joints) == 61 and set(policy_joints) == set(H2_UPPER_BODY_JOINT_NAMES)
    sim_to_policy = np.array([H2_UPPER_BODY_JOINT_NAMES.index(j) for j in policy_joints], dtype=np.int64)
    policy_to_sim = np.array([policy_joints.index(j) for j in H2_UPPER_BODY_JOINT_NAMES], dtype=np.int64)

    # Connect to remote GR00T N1.7 ZMQ Policy Server
    client = PolicyClient(host=args_cli.host, port=args_cli.port, strict=False)
    if not client.ping():
        raise ConnectionError(f"Cannot reach GR00T ZMQ server at {args_cli.host}:{args_cli.port}")
    print(f"[eval] Connected to GR00T N1.7 server at {args_cli.host}:{args_cli.port}")

    ensure_environments_registered()
    specs = load_lcd_specs()
    nom_fix_pos = np.array(compute_lcd_fixture_pose(specs), dtype=np.float64)
    nom_tray_pos_t, nom_tray_yaw_deg, _ = compute_lcd_tray_pose(specs)
    nom_tray_pos = np.array(nom_tray_pos_t, dtype=np.float64)
    pocket_floor_z = float(specs["tray"]["pocket_floor_z_local_m"])
    table_bounds = specs["table"]["top_bounds_xy"]
    tray_outer_xy = (float(specs["tray"]["outer_size_m"][0]), float(specs["tray"]["outer_size_m"][1]))

    arena_env = LcdPanelTransferEnvironment().build(
        LcdPanelTransferEnvironmentCfg(
            embodiment="h2_fixed_joint",
            teleop_device=None,
            enable_cameras=True,
            episode_length_s=60.0,
        )
    )
    builder = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg(num_envs=1, presets="physx"))
    env_cfg, env_kwargs = builder.build_env_cfg()
    env_cfg.terminations.success = None
    env_cfg.terminations.time_out = None
    env_cfg.recorders = None
    # Match 30 Hz training FPS natively while keeping 120 Hz PhysX physics (dt=1/120, decimation=4)
    env_cfg.sim.dt = 1.0 / 120.0
    env_cfg.decimation = 4
    env_cfg.sim.render_interval = 4

    env, _ = builder.make_registered_and_return_cfg(env_cfg=env_cfg, env_kwargs=env_kwargs)
    uenv = env.unwrapped
    task_desc = arena_env.task.task_description
    robot = uenv.scene["robot"]
    upper_ids, _ = robot.find_joints(H2_UPPER_BODY_JOINT_NAMES, preserve_order=True)
    upper_ids_t = torch.tensor(upper_ids, device=uenv.device, dtype=torch.long)

    # Collision-free held-out layout sampler (exact same hard geometry constraints as Mimic generator)
    def _box_poly(cx, cy, hx, hy, yaw_deg):
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        loc = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64)
        return loc @ np.array([[c, -s], [s, c]]).T + np.array([cx, cy])

    def _poly_gap(pa, pb):
        # SAT overlap test + edge-vertex min dist
        for poly in (pa, pb):
            for i in range(4):
                e = poly[(i + 1) % 4] - poly[i]
                ax = np.array([-e[1], e[0]])
                n = np.linalg.norm(ax)
                if n > 1e-12:
                    ax /= n
                    if (pa @ ax).max() < (pb @ ax).min() or (pb @ ax).max() < (pa @ ax).min():
                        break
            else:
                continue
            break
        else:
            return 0.0
        best = float("inf")
        for pts_src, pts_dst in ((pa, pb), (pb, pa)):
            for p in pts_src:
                for j in range(4):
                    a, b = pts_dst[j], pts_dst[(j + 1) % 4]
                    ab = b - a
                    d = float(np.dot(ab, ab))
                    t = 0.0 if d < 1e-12 else max(0.0, min(1.0, float(np.dot(p - a, ab)) / d))
                    best = min(best, float(np.linalg.norm(p - (a + t * ab))))
        return best

    def _sample_eval_layout(rng: np.random.Generator, nominal: bool = False) -> dict:
        if nominal:
            return {
                "fix_xy": (float(nom_fix_pos[0]), float(nom_fix_pos[1])),
                "fix_yaw_deg": 0.0,
                "fix_delta": (0.0, 0.0, 0.0),
                "tray_xy": (float(nom_tray_pos[0]), float(nom_tray_pos[1])),
                "tray_yaw_deg": float(nom_tray_yaw_deg),
                "tray_delta": (0.0, 0.0, 0.0),
                "nominal": True,
            }
        for _ in range(500):
            fx_d = float(rng.uniform(*args_cli.fix_dx))
            fy_d = float(rng.uniform(*args_cli.fix_dy))
            fyaw_d = float(rng.uniform(*args_cli.fix_dyaw))
            tx_d = float(rng.uniform(*args_cli.tray_dx))
            ty_d = float(rng.uniform(*args_cli.tray_dy))
            tyaw_d = float(rng.uniform(*args_cli.tray_dyaw))
            if (fx_d > 0.045 and fy_d < -0.055) or (tx_d > 0.035 and ty_d > 0.045):
                continue
            fx, fy = nom_fix_pos[0] + fx_d, nom_fix_pos[1] + fy_d
            tx, ty, tyaw = nom_tray_pos[0] + tx_d, nom_tray_pos[1] + ty_d, nom_tray_yaw_deg + tyaw_d
            tp = _box_poly(tx, ty, 0.5 * tray_outer_xy[0], 0.5 * tray_outer_xy[1], tyaw)
            fp = _box_poly(fx, fy, 0.14, 0.215, fyaw_d)
            if (
                tp[:, 0].min() < float(table_bounds["x_min"]) + 0.010
                or tp[:, 0].max() > float(table_bounds["x_max"]) - 0.02
                or tp[:, 1].min() < float(table_bounds["y_min"]) + 0.02
                or tp[:, 1].max() > float(table_bounds["y_max"]) - 0.02
                or fp[:, 0].min() < 0.300
                or _poly_gap(tp, fp) < args_cli.min_clearance_m
            ):
                continue
            return {
                "fix_xy": (float(fx), float(fy)),
                "fix_yaw_deg": float(fyaw_d),
                "fix_delta": (round(fx_d, 4), round(fy_d, 4), round(fyaw_d, 2)),
                "tray_xy": (float(tx), float(ty)),
                "tray_yaw_deg": float(tyaw),
                "tray_delta": (round(tx_d, 4), round(ty_d, 4), round(tyaw_d, 2)),
                "nominal": False,
            }
        raise RuntimeError("Could not sample collision-free eval layout")

    out_dir = Path(args_cli.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = out_dir / "videos"
    rng = np.random.default_rng(args_cli.eval_seed)

    episodes: list[dict] = []
    t_eval_start = time.time()

    for ep_i in range(args_cli.num_episodes):
        layout = _sample_eval_layout(rng, nominal=bool(args_cli.include_nominal_first and ep_i == 0))
        env.reset()

        env_origin = uenv.scene.env_origins[0]
        fix_obj = uenv.scene["lcd_fixture"]
        tray_obj = uenv.scene["lcd_tray"]
        prod_obj = uenv.scene["lcd_product"]

        new_fix_pos = np.array([layout["fix_xy"][0], layout["fix_xy"][1], nom_fix_pos[2]], dtype=np.float64)
        new_tray_pos = np.array([layout["tray_xy"][0], layout["tray_xy"][1], nom_tray_pos[2]], dtype=np.float64)

        fix_pose_t = torch.zeros((1, 7), device=uenv.device, dtype=torch.float32)
        fix_pose_t[0, :3] = torch.tensor(new_fix_pos, device=uenv.device, dtype=torch.float32) + env_origin
        fix_pose_t[0, 3:] = torch.tensor(Rotation.from_euler("z", layout["fix_yaw_deg"], degrees=True).as_quat(), device=uenv.device, dtype=torch.float32)
        fix_obj.write_root_pose_to_sim(fix_pose_t)

        tray_pose_t = torch.zeros((1, 7), device=uenv.device, dtype=torch.float32)
        tray_pose_t[0, :3] = torch.tensor(new_tray_pos, device=uenv.device, dtype=torch.float32) + env_origin
        tray_pose_t[0, 3:] = torch.tensor(Rotation.from_euler("z", layout["tray_yaw_deg"], degrees=True).as_quat(), device=uenv.device, dtype=torch.float32)
        tray_obj.write_root_pose_to_sim(tray_pose_t)

        prod_init = compute_product_on_fixture_pose(specs, fixture_pos_xyz=tuple(new_fix_pos), fixture_yaw_deg=layout["fix_yaw_deg"])
        prod_pose_t = torch.zeros((1, 7), device=uenv.device, dtype=torch.float32)
        prod_pose_t[0, :3] = torch.tensor(prod_init.position_xyz, device=uenv.device, dtype=torch.float32) + env_origin
        prod_pose_t[0, 3:] = torch.tensor(prod_init.rotation_xyzw, device=uenv.device, dtype=torch.float32)
        prod_obj.write_root_pose_to_sim(prod_pose_t)
        prod_obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=uenv.device, dtype=torch.float32))
        uenv.scene.write_data_to_sim()

        # Render 1 warmup step holding initial pose so Fabric flushes randomized Fixture/Tray/LCD into RTX cameras!
        hold_q = robot.data.joint_pos[:, upper_ids_t].clone()
        env.step(hold_q)
        if uenv.progress_tracker is not None:
            uenv.progress_tracker.reset(torch.tensor([0], device=uenv.device))

        extracted_seen = False
        placed_seen = False
        success_streak = 0
        succeeded = False
        peak_speed = 0.0
        hud_frames: list[np.ndarray] = []
        action_queue: list[np.ndarray] = []
        last_m = None
        query_ms_list: list[float] = []

        for step_i in range(args_cli.max_policy_steps):
            ego = uenv.scene["ego_head"].data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
            lw = uenv.scene["left_wrist"].data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
            rw = uenv.scene["right_wrist"].data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
            if ego.dtype != np.uint8:
                ego = np.clip(ego * 255.0, 0, 255).astype(np.uint8)
                lw = np.clip(lw * 255.0, 0, 255).astype(np.uint8)
                rw = np.clip(rw * 255.0, 0, 255).astype(np.uint8)

            if not action_queue:
                q_sim = robot.data.joint_pos[0, upper_ids_t].detach().cpu().numpy().astype(np.float32)
                q_pol = q_sim[sim_to_policy]
                req = {
                    "language": {"annotation.human.task_description": [[task_desc]]},
                    "video": {
                        "ego_head": ego[None, None, ...],
                        "left_wrist": lw[None, None, ...],
                        "right_wrist": rw[None, None, ...],
                    },
                    "state": {
                        "waist": q_pol[None, None, 0:3],
                        "left_arm": q_pol[None, None, 3:10],
                        "right_arm": q_pol[None, None, 10:17],
                        "left_hand": q_pol[None, None, 17:39],
                        "right_hand": q_pol[None, None, 39:61],
                    },
                }
                tq0 = time.perf_counter()
                pred_dict, _ = client.get_action(req)
                query_ms_list.append((time.perf_counter() - tq0) * 1000.0)
                chunk_pol = np.concatenate(
                    [
                        np.asarray(pred_dict["waist"][0], dtype=np.float32),
                        np.asarray(pred_dict["left_arm"][0], dtype=np.float32),
                        np.asarray(pred_dict["right_arm"][0], dtype=np.float32),
                        np.asarray(pred_dict["left_hand"][0], dtype=np.float32),
                        np.asarray(pred_dict["right_hand"][0], dtype=np.float32),
                    ],
                    axis=-1,
                )  # (H, 61)
                n_exec = min(int(args_cli.action_chunk_length), int(chunk_pol.shape[0]))
                for k in range(n_exec):
                    action_queue.append(chunk_pol[k, policy_to_sim])

            act_sim = action_queue.pop(0)
            act_t = torch.as_tensor(act_sim, device=uenv.device, dtype=torch.float32).unsqueeze(0)
            env.step(act_t)

            m = compute_lcd_subtask_metrics(
                uenv,
                fixture_pos_xyz=prod_init.position_xyz,
                tray_pos_xyz=None,
                pocket_floor_z_local=pocket_floor_z,
            )
            last_m = m
            if bool(m["extracted"][0].item()):
                extracted_seen = True
            if extracted_seen and bool(m["placed_in_tray"][0].item()):
                placed_seen = True
            spd = float(m["speed_mps"][0].item())
            peak_speed = max(peak_speed, spd)

            uenv.update_task_progress()
            complete = bool(uenv.progress_tracker.is_complete()[0].item())

            if args_cli.save_videos:
                stage_txt = "D:COMPLETE" if complete else ("C:IN_TRAY" if placed_seen else ("B:TRANSPORT" if extracted_seen else "A:APPROACH"))
                hud_frames.append(
                    _make_hud_frame(
                        ego, lw, rw,
                        [
                            f"ep_{ep_i:02d} | step={step_i+1}/{args_cli.max_policy_steps} | {stage_txt} | fixΔ={layout['fix_delta']} trayΔ={layout['tray_delta']}",
                            f"tilt={float(m['tilt_deg'][0]):.1f}deg  yaw={float(m['yaw_err_deg'][0]):.1f}deg  v={spd:.3f}m/s  clr={float(m['min_hand_clearance_m'][0])*100:.1f}cm",
                        ],
                    )
                )

            if complete:
                success_streak += 1
                if success_streak >= args_cli.num_success_steps:
                    succeeded = True
                    break
            else:
                success_streak = 0

        video_path = None
        if args_cli.save_videos and hud_frames:
            vp = video_dir / f"ep_{ep_i:02d}_{'PASS' if succeeded else 'FAIL'}.mp4"
            _encode_h264(hud_frames, vp, fps=30)
            video_path = str(vp)

        rec = {
            "episode": ep_i,
            "success": succeeded,
            "stage_a_extracted": extracted_seen,
            "stage_c_placed_in_tray": placed_seen,
            "steps": step_i + 1,
            "layout": layout,
            "peak_lcd_speed_mps": round(peak_speed, 4),
            "final_tilt_deg": round(float(last_m["tilt_deg"][0].item()), 2) if last_m else None,
            "final_yaw_err_deg": round(float(last_m["yaw_err_deg"][0].item()), 2) if last_m else None,
            "final_hand_clearance_cm": round(float(last_m["min_hand_clearance_m"][0].item()) * 100.0, 2) if last_m else None,
            "mean_query_ms": round(float(np.mean(query_ms_list)), 1) if query_ms_list else None,
            "video": video_path,
        }
        episodes.append(rec)
        print(
            f"[eval] ep_{ep_i:02d} {'✓ PASS' if succeeded else '✗ FAIL'} | steps={rec['steps']:3d} | "
            f"ext={extracted_seen} placed={placed_seen} | tilt={rec['final_tilt_deg']}° yaw={rec['final_yaw_err_deg']}° "
            f"clr={rec['final_hand_clearance_cm']}cm | rpc={rec['mean_query_ms']}ms | fixΔ={layout['fix_delta']} trayΔ={layout['tray_delta']}"
        )

    n_ep = len(episodes)
    summary = {
        "created_at": datetime.now().isoformat(),
        "server": f"{args_cli.host}:{args_cli.port}",
        "eval_seed": args_cli.eval_seed,
        "action_chunk_length": args_cli.action_chunk_length,
        "num_episodes": n_ep,
        "stage_a_extract_rate": round(sum(e["stage_a_extracted"] for e in episodes) / max(1, n_ep), 4),
        "stage_c_place_rate": round(sum(e["stage_c_placed_in_tray"] for e in episodes) / max(1, n_ep), 4),
        "full_success_rate": round(sum(e["success"] for e in episodes) / max(1, n_ep), 4),
        "elapsed_s": round(time.time() - t_eval_start, 1),
        "episodes": episodes,
    }
    report_path = out_dir / "eval_report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\n[eval] SUMMARY ({n_ep} episodes): "
        f"Stage-A Extract={summary['stage_a_extract_rate']*100:.1f}% | "
        f"Stage-C Place={summary['stage_c_place_rate']*100:.1f}% | "
        f"Full Success={summary['full_success_rate']*100:.1f}%\n"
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
