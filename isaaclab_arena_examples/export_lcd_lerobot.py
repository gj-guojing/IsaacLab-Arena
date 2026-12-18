#!/usr/bin/env python3
# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Export rendered 3-camera LCD+H2 HDF5 datasets into a unified GR00T N1.7 (LeRobot v2.1) & v3-ready data lake.

Features:
  - Merges multiple rendered_3cam.hdf5 sources (real PICO 4 Ultra seeds + randomized Mimic shards)
  - Remaps 61-D upper-body joints into clean contiguous semantic groups:
      waist [0:3], left_arm [3:10], right_arm [10:17], left_hand [17:39], right_hand [39:61]
  - Preserves dual-track state/action signals for GR00T N1.7, GR00T 2, Pi0, and OpenWAM:
      * observation.state (61-D), action (61-D), observation.state_vel (61-D)
      * observation.eef_rot6d_pelvis (18-D: left 9D + right 9D XYZ_ROT6D, 0 NaN)
      * observation.head_cam_pose_w (7-D), observation.lcd_pose_env (7-D), observation.subtask_phase (1-D)
      * action.pink_eef_hand (58-D)
  - Encodes 3x 16:9 640x360 cameras (ego_head, left_wrist, right_wrist) in parallel H.264 yuv420p (gop=15)
  - Computes exact meta/stats.json (mean, std, min, max, q01, q99) + modality.json + info.json + episodes.jsonl
  - Rejects any episode with NaN/Inf or frame-length mismatch.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Canonical H2 upper-body joint order as stored in rendered_3cam.hdf5 (matches h2_fixed_base.py)
H2_WAIST_JOINTS: list[str] = [
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
]
H2_LEFT_ARM_JOINTS: list[str] = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]
H2_RIGHT_ARM_JOINTS: list[str] = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
H2_SIM_HAND_JOINTS: list[str] = [
    "left_thumb_CMC_FE", "left_index_MCP_FE", "left_middle_MCP_FE", "left_ring_MCP_FE", "left_pinky_CMC",
    "right_thumb_CMC_FE", "right_index_MCP_FE", "right_middle_MCP_FE", "right_ring_MCP_FE", "right_pinky_CMC",
    "left_thumb_CMC_AA", "left_index_MCP_AA", "left_middle_MCP_AA", "left_ring_MCP_AA", "left_pinky_MCP_FE",
    "right_thumb_CMC_AA", "right_index_MCP_AA", "right_middle_MCP_AA", "right_ring_MCP_AA", "right_pinky_MCP_FE",
    "left_thumb_MCP_FE", "left_index_PIP", "left_middle_PIP", "left_ring_PIP", "left_pinky_MCP_AA",
    "right_thumb_MCP_FE", "right_index_PIP", "right_middle_PIP", "right_ring_PIP", "right_pinky_MCP_AA",
    "left_thumb_MCP_AA", "left_index_DIP", "left_middle_DIP", "left_ring_DIP", "left_pinky_PIP",
    "right_thumb_MCP_AA", "right_index_DIP", "right_middle_DIP", "right_ring_DIP", "right_pinky_PIP",
    "left_thumb_IP", "left_pinky_DIP", "right_thumb_IP", "right_pinky_DIP",
]
H2_SIM_UPPER_JOINTS: list[str] = H2_WAIST_JOINTS + H2_LEFT_ARM_JOINTS + H2_RIGHT_ARM_JOINTS + H2_SIM_HAND_JOINTS

# Clean contiguous grouped policy order for GR00T N1.7 / GR00T 2 / Pi0
H2_LEFT_HAND_JOINTS: list[str] = [j for j in H2_SIM_HAND_JOINTS if j.startswith("left_")]
H2_RIGHT_HAND_JOINTS: list[str] = [j for j in H2_SIM_HAND_JOINTS if j.startswith("right_")]
H2_POLICY_UPPER_JOINTS: list[str] = (
    H2_WAIST_JOINTS + H2_LEFT_ARM_JOINTS + H2_RIGHT_ARM_JOINTS + H2_LEFT_HAND_JOINTS + H2_RIGHT_HAND_JOINTS
)
SIM_TO_POLICY_PERM: np.ndarray = np.array(
    [H2_SIM_UPPER_JOINTS.index(name) for name in H2_POLICY_UPPER_JOINTS], dtype=np.int64
)

CAMERA_MAP: dict[str, str] = {
    "ego_head": "observation.images.ego_head",
    "left_wrist": "observation.images.left_wrist",
    "right_wrist": "observation.images.right_wrist",
}

DEFAULT_TASK_DESCRIPTION = (
    "Pinch the thin LCD panel from the tilted fixture with both hands, "
    "extract it cleanly, rotate it 90 degrees, and place it flat into the left pink foam tray."
)


def _encode_h264_clip(frames: np.ndarray, out_path: Path, fps: int = 30, gop: int = 15, crf: int = 20) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    T, H, W, C = frames.shape
    assert C == 3 and frames.dtype == np.uint8, f"Expected (T, H, W, 3) uint8, got {frames.shape} {frames.dtype}"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(gop),
        "-keyint_min",
        str(gop),
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    try:
        proc.stdin.write(np.ascontiguousarray(frames).tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) for {out_path}: {err}")


def _build_modality_json() -> dict:
    return {
        "state": {
            "waist": {"start": 0, "end": 3, "original_key": "observation.state"},
            "left_arm": {"start": 3, "end": 10, "original_key": "observation.state"},
            "right_arm": {"start": 10, "end": 17, "original_key": "observation.state"},
            "left_hand": {"start": 17, "end": 39, "original_key": "observation.state"},
            "right_hand": {"start": 39, "end": 61, "original_key": "observation.state"},
        },
        "action": {
            "waist": {"start": 0, "end": 3, "original_key": "action"},
            "left_arm": {"start": 3, "end": 10, "original_key": "action"},
            "right_arm": {"start": 10, "end": 17, "original_key": "action"},
            "left_hand": {"start": 17, "end": 39, "original_key": "action"},
            "right_hand": {"start": 39, "end": 61, "original_key": "action"},
        },
        "video": {
            "ego_head": {"original_key": "observation.images.ego_head"},
            "left_wrist": {"original_key": "observation.images.left_wrist"},
            "right_wrist": {"original_key": "observation.images.right_wrist"},
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }


def _compute_feature_stats(arrays: list[np.ndarray]) -> dict:
    cat = np.concatenate(arrays, axis=0).astype(np.float64)
    if cat.ndim == 1:
        cat = cat[:, None]
    return {
        "mean": np.mean(cat, axis=0).tolist(),
        "std": np.std(cat, axis=0).tolist(),
        "min": np.min(cat, axis=0).tolist(),
        "max": np.max(cat, axis=0).tolist(),
        "q01": np.quantile(cat, 0.01, axis=0).tolist(),
        "q99": np.quantile(cat, 0.99, axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export rendered 3-cam LCD+H2 HDF5s into unified LeRobot dataset.")
    parser.add_argument(
        "--inputs",
        type=str,
        nargs="+",
        required=True,
        help="Input rendered_3cam.hdf5 files (merged in order).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Target output directory for the LeRobot dataset.",
    )
    parser.add_argument("--fps", type=int, default=30, help="Dataset FPS (default 30).")
    parser.add_argument("--gop", type=int, default=15, help="H.264 GOP size (default 15).")
    parser.add_argument("--crf", type=int, default=20, help="H.264 CRF quality (default 20).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel ffmpeg encoding workers.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output_dir if present.")
    args = parser.parse_args()

    out_root = Path(args.output_dir).expanduser().resolve()
    if out_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory exists (pass --overwrite to replace): {out_root}")
        shutil.rmtree(out_root)
    (out_root / "meta").mkdir(parents=True, exist_ok=True)

    chunks_size = 1000
    t0 = time.time()
    episodes_meta: list[dict] = []
    lineage: list[dict] = []
    stats_accum: dict[str, list[np.ndarray]] = {
        "observation.state": [],
        "action": [],
        "observation.state_vel": [],
        "observation.eef_rot6d_pelvis": [],
        "observation.head_cam_pose_w": [],
        "observation.lcd_pose_env": [],
        "action.pink_eef_hand": [],
    }
    video_hw: tuple[int, int] | None = None
    ep_index = 0
    global_index = 0
    encode_futures: list[concurrent.futures.Future] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for src_str in args.inputs:
            src_path = Path(src_str).expanduser().resolve()
            if not src_path.is_file():
                raise FileNotFoundError(f"Input HDF5 not found: {src_path}")
            with h5py.File(src_path, "r") as f:
                data_grp = f["data"]
                demo_names = sorted(
                    data_grp.keys(), key=lambda s: int(s.split("_")[-1]) if s.split("_")[-1].isdigit() else s
                )
                print(f"[export] Reading {src_path} ({len(demo_names)} demos)...")
                for dname in demo_names:
                    dg = data_grp[dname]
                    if not bool(dg.attrs.get("success", True)):
                        print(f"  [skip] {src_path.name}/{dname}: success=False")
                        continue

                    con = dg["lcd_contract"]
                    obs = dg["obs"]
                    imgs = dg["images"]

                    state_sim = np.asarray(con["upper_body_joint_pos"][()], dtype=np.float32)
                    vel_sim = np.asarray(con["upper_body_joint_vel"][()], dtype=np.float32)
                    act_sim = np.asarray(con["upper_body_joint_target"][()], dtype=np.float32)
                    l_eef9 = np.asarray(con["left_eef_rot6d_pelvis"][()], dtype=np.float32)
                    r_eef9 = np.asarray(con["right_eef_rot6d_pelvis"][()], dtype=np.float32)
                    lcd_pose = np.asarray(con["lcd_pose_env"][()], dtype=np.float32)
                    subtask = np.asarray(con["subtask_phase"][()], dtype=np.int32)
                    if subtask.ndim == 1:
                        subtask = subtask[:, None]
                    head_pose = np.asarray(obs["head_cam_pose_w"][()], dtype=np.float32)
                    pink_act = np.asarray(dg["actions"][()], dtype=np.float32)

                    # Reorder 61-D sim order -> grouped policy order
                    state = state_sim[:, SIM_TO_POLICY_PERM]
                    state_vel = vel_sim[:, SIM_TO_POLICY_PERM]
                    action = act_sim[:, SIM_TO_POLICY_PERM]
                    eef_18d = np.concatenate([l_eef9, r_eef9], axis=-1)

                    n = int(state.shape[0])
                    assert state.shape == (n, 61) and action.shape == (n, 61) and state_vel.shape == (n, 61)
                    assert eef_18d.shape == (n, 18) and head_pose.shape == (n, 7) and lcd_pose.shape == (n, 7)
                    assert pink_act.shape == (n, 58) and subtask.shape == (n, 1)

                    # Strict NaN/Inf gate
                    for arr_name, arr in [
                        ("state", state),
                        ("action", action),
                        ("state_vel", state_vel),
                        ("eef_18d", eef_18d),
                        ("head_pose", head_pose),
                        ("lcd_pose", lcd_pose),
                        ("pink_act", pink_act),
                    ]:
                        if not np.isfinite(arr).all():
                            raise ValueError(f"Non-finite value in {src_path}/{dname}/{arr_name}!")

                    # Schedule parallel H.264 encoding for all 3 cameras
                    chunk_idx = ep_index // chunks_size
                    for cam_src, cam_lr in CAMERA_MAP.items():
                        frames = np.asarray(imgs[cam_src][()], dtype=np.uint8)
                        if frames.shape[0] != n:
                            raise ValueError(f"Frame mismatch in {src_path}/{dname}/{cam_src}: {frames.shape[0]} != {n}")
                        hw = (int(frames.shape[1]), int(frames.shape[2]))
                        if video_hw is None:
                            video_hw = hw
                        elif hw != video_hw:
                            raise ValueError(f"Resolution mismatch {hw} != {video_hw}")
                        vid_path = out_root / f"videos/chunk-{chunk_idx:03d}/{cam_lr}/episode_{ep_index:06d}.mp4"
                        encode_futures.append(pool.submit(_encode_h264_clip, frames, vid_path, args.fps, args.gop, args.crf))

                    # Write Parquet episode
                    idx = np.arange(n, dtype=np.int64)
                    table = pa.table(
                        {
                            "observation.state": pa.array(list(state), type=pa.list_(pa.float32(), 61)),
                            "action": pa.array(list(action), type=pa.list_(pa.float32(), 61)),
                            "observation.state_vel": pa.array(list(state_vel), type=pa.list_(pa.float32(), 61)),
                            "observation.eef_rot6d_pelvis": pa.array(list(eef_18d), type=pa.list_(pa.float32(), 18)),
                            "observation.head_cam_pose_w": pa.array(list(head_pose), type=pa.list_(pa.float32(), 7)),
                            "observation.lcd_pose_env": pa.array(list(lcd_pose), type=pa.list_(pa.float32(), 7)),
                            "observation.subtask_phase": pa.array(list(subtask), type=pa.list_(pa.int32(), 1)),
                            "action.pink_eef_hand": pa.array(list(pink_act), type=pa.list_(pa.float32(), 58)),
                            "timestamp": pa.array((idx / float(args.fps)).astype(np.float32)),
                            "frame_index": pa.array(idx),
                            "episode_index": pa.array(np.full(n, ep_index, dtype=np.int64)),
                            "index": pa.array(np.arange(global_index, global_index + n, dtype=np.int64)),
                            "task_index": pa.array(np.zeros(n, dtype=np.int64)),
                        }
                    )
                    pq_path = out_root / f"data/chunk-{chunk_idx:03d}/episode_{ep_index:06d}.parquet"
                    pq_path.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(table, pq_path)

                    stats_accum["observation.state"].append(state)
                    stats_accum["action"].append(action)
                    stats_accum["observation.state_vel"].append(state_vel)
                    stats_accum["observation.eef_rot6d_pelvis"].append(eef_18d)
                    stats_accum["observation.head_cam_pose_w"].append(head_pose)
                    stats_accum["observation.lcd_pose_env"].append(lcd_pose)
                    stats_accum["action.pink_eef_hand"].append(pink_act)

                    episodes_meta.append(
                        {"episode_index": ep_index, "tasks": [DEFAULT_TASK_DESCRIPTION], "length": n}
                    )
                    lineage.append(
                        {
                            "episode_index": ep_index,
                            "source_hdf5": str(src_path),
                            "source_demo": dname,
                            "frames": n,
                        }
                    )
                    ep_index += 1
                    global_index += n

        # Wait for all H.264 encodes to finish and raise any errors
        for fut in encode_futures:
            fut.result()

    assert ep_index > 0 and video_hw is not None, "No episodes exported!"
    H, W = video_hw
    total_episodes = ep_index
    total_frames = global_index
    total_chunks = (total_episodes + chunks_size - 1) // chunks_size

    features = {
        "observation.state": {"dtype": "float32", "shape": [61], "names": H2_POLICY_UPPER_JOINTS},
        "action": {"dtype": "float32", "shape": [61], "names": H2_POLICY_UPPER_JOINTS},
        "observation.state_vel": {"dtype": "float32", "shape": [61], "names": H2_POLICY_UPPER_JOINTS},
        "observation.eef_rot6d_pelvis": {
            "dtype": "float32",
            "shape": [18],
            "names": [f"left_eef_{k}" for k in ("x", "y", "z", "r00", "r10", "r20", "r01", "r11", "r21")]
            + [f"right_eef_{k}" for k in ("x", "y", "z", "r00", "r10", "r20", "r01", "r11", "r21")],
        },
        "observation.head_cam_pose_w": {
            "dtype": "float32",
            "shape": [7],
            "names": ["x", "y", "z", "qx", "qy", "qz", "qw"],
        },
        "observation.lcd_pose_env": {
            "dtype": "float32",
            "shape": [7],
            "names": ["x", "y", "z", "qx", "qy", "qz", "qw"],
        },
        "observation.subtask_phase": {"dtype": "int32", "shape": [1], "names": ["phase"]},
        "action.pink_eef_hand": {"dtype": "float32", "shape": [58], "names": [f"pink_{i}" for i in range(58)]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for cam_lr in CAMERA_MAP.values():
        features[cam_lr] = {
            "dtype": "video",
            "shape": [H, W, 3],
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": float(args.fps),
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }

    info = {
        "codebase_version": "v2.1",
        "robot_type": "unitree_h2plus_fixed_base_sharpa22",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": total_episodes * len(CAMERA_MAP),
        "total_chunks": total_chunks,
        "chunks_size": chunks_size,
        "fps": args.fps,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }

    (out_root / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out_root / "meta" / "modality.json").write_text(json.dumps(_build_modality_json(), indent=2) + "\n")
    (out_root / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": DEFAULT_TASK_DESCRIPTION}) + "\n"
    )
    (out_root / "meta" / "episodes.jsonl").write_text(
        "".join(json.dumps(ep) + "\n" for ep in episodes_meta)
    )
    stats = {k: _compute_feature_stats(v) for k, v in stats_accum.items()}
    (out_root / "meta" / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (out_root / "meta" / "lcd_h2_joint_order.json").write_text(
        json.dumps(
            {
                "created_at": datetime.now().isoformat(),
                "policy_upper_joints_61d": H2_POLICY_UPPER_JOINTS,
                "sim_upper_joints_61d": H2_SIM_UPPER_JOINTS,
                "sim_to_policy_perm": SIM_TO_POLICY_PERM.tolist(),
                "groups": {
                    "waist": H2_WAIST_JOINTS,
                    "left_arm": H2_LEFT_ARM_JOINTS,
                    "right_arm": H2_RIGHT_ARM_JOINTS,
                    "left_hand": H2_LEFT_HAND_JOINTS,
                    "right_hand": H2_RIGHT_HAND_JOINTS,
                },
                "cameras": CAMERA_MAP,
                "lineage": lineage,
            },
            indent=2,
        )
        + "\n"
    )

    elapsed = time.time() - t0
    print(
        f"\n[export] DONE in {elapsed:.1f}s!\n"
        f"  Output   : {out_root}\n"
        f"  Episodes : {total_episodes} | Frames: {total_frames} @ {args.fps} Hz\n"
        f"  Videos   : {total_episodes * len(CAMERA_MAP)} H.264 clips ({W}x{H}, gop={args.gop})\n"
        f"  NaNs     : 0 (verified across all low-dim columns)\n"
    )


if __name__ == "__main__":
    main()
