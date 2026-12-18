#!/usr/bin/env python3
"""Stage 2 Default-First Verification: Load unmodified LCD workstation assets + locked-root Unitree H2 Plus + Sharpa 22-DoF in Isaac Lab 3.0.0."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Stage 2 LCD + Locked-Root H2 verification.")
parser.add_argument("--num_steps", type=int, default=120, help="Number of physics steps to simulate.")
parser.add_argument(
    "--out_dir",
    type=str,
    default=str(Path.home() / "GitRepo/groot_pipeline/stage2_lcd_verify"),
    help="Directory to save rendered verification PNGs and summary JSON.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from PIL import Image
from scipy.spatial.transform import Rotation

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass


LCD_ASSETS_DIR = Path("/home/guojing/GitRepo/lcd_panel_inspection_sim/assets")
H2_ARENA_USD = (
    Path.home()
    / ".cache/e2e-reference-app/h2plus/arena/"
    "cad338af883e420613a505da8e990d33d25699821554916a424ed24478a6f858/"
    "recipe-3/2fa2f8219b23ebcb21bf72f487a9341e8d4e77512bd7c8b520380852b08c88da/"
    "unitree_h2_arena.usdc"
)


def wxyz_to_xyzw(q: list[float]) -> tuple[float, float, float, float]:
    return (float(q[1]), float(q[2]), float(q[3]), float(q[0]))


def compute_product_on_fixture_pose(specs: dict) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Compute world (pos, quat_xyzw) of LCD product resting on fixture at rotor_angle=0."""
    fix_pos = np.array(specs["fixture"]["world_pose"]["position"], dtype=np.float64)
    rotor_in_base = np.array(specs["fixture"]["rotor_joint"]["local_pos_in_base"], dtype=np.float64)
    prod_in_rotor = np.array(
        specs["fixture"]["product_resting_on_fixture_local"]["center_in_rotor"], dtype=np.float64
    )
    r_prod_in_rotor = np.array(
        specs["fixture"]["product_resting_on_fixture_local"]["R_prod_in_rotor"], dtype=np.float64
    )
    world_pos = fix_pos + rotor_in_base + prod_in_rotor
    quat_xyzw = Rotation.from_matrix(r_prod_in_rotor).as_quat()  # scipy returns xyzw
    return tuple(float(v) for v in world_pos), tuple(float(v) for v in quat_xyzw)


def build_scene_cfg(specs: dict) -> InteractiveSceneCfg:
    table_pos = tuple(float(v) for v in specs["table"]["world_pose"]["position"])
    table_rot_xyzw = wxyz_to_xyzw(specs["table"]["world_pose"]["quat_wxyz"])
    fixture_pos = tuple(float(v) for v in specs["fixture"]["world_pose"]["position"])
    tray_pos = tuple(float(v) for v in specs["tray"]["world_pose"]["position"])
    product_pos, product_rot_xyzw = compute_product_on_fixture_pose(specs)

    @configclass
    class LcdH2SceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/defaultGroundPlane",
            spawn=sim_utils.GroundPlaneCfg(),
        )
        dome_light = AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.9, 0.9, 0.95)),
        )
        # Unmodified LCD workstation assets (default-first)
        table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.UsdFileCfg(usd_path=str(LCD_ASSETS_DIR / "table.usd")),
            init_state=AssetBaseCfg.InitialStateCfg(pos=table_pos, rot=table_rot_xyzw),
        )
        tray = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Tray",
            spawn=sim_utils.UsdFileCfg(usd_path=str(LCD_ASSETS_DIR / "tray.usd")),
            init_state=AssetBaseCfg.InitialStateCfg(pos=tray_pos, rot=(0.0, 0.0, 0.0, 1.0)),
        )
        fixture = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Fixture",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(LCD_ASSETS_DIR / "fixture.usd"),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=fixture_pos, rot=(0.0, 0.0, 0.0, 1.0)),
            actuators={
                "rotor": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    stiffness=0.0,
                    damping=4.0,
                ),
            },
        )
        product = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Product",
            spawn=sim_utils.UsdFileCfg(usd_path=str(LCD_ASSETS_DIR / "product.usd")),
            init_state=RigidObjectCfg.InitialStateCfg(pos=product_pos, rot=product_rot_xyzw),
        )
        # Unitree H2 Plus + Sharpa 22-DoF (pelvis locked at runtime via FixedJoint before sim.reset)
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(H2_ARENA_USD),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.98),
                rot=(0.0, 0.0, 0.0, 1.0),
                joint_pos={".*": 0.0},
            ),
            actuators={
                "legs_and_waist": ImplicitActuatorCfg(
                    joint_names_expr=[".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "waist_.*"],
                    stiffness=300.0,
                    damping=10.0,
                ),
                "arms": ImplicitActuatorCfg(
                    joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*"],
                    stiffness=200.0,
                    damping=5.0,
                ),
                "wrists": ImplicitActuatorCfg(
                    joint_names_expr=[".*_wrist_.*"],
                    stiffness=20.0,
                    damping=1.0,
                ),
                "head": ImplicitActuatorCfg(
                    joint_names_expr=["head_.*"],
                    stiffness=50.0,
                    damping=2.0,
                ),
                "sharpa_hands": ImplicitActuatorCfg(
                    joint_names_expr=["(left|right)_(thumb|index|middle|ring|pinky)_.*"],
                    stiffness=20.0,
                    damping=1.0,
                ),
            },
        )
        overview_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/OverviewCam",
            update_period=0.0,
            height=720,
            width=1280,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.1, 20.0)),
            offset=CameraCfg.OffsetCfg(
                pos=(1.55, -1.25, 1.95),
                rot=(0.0, 0.0, 0.0, 1.0),
                convention="world",
            ),
        )

    return LcdH2SceneCfg(num_envs=1, env_spacing=4.0)


def main() -> None:
    out_dir = Path(args_cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = json.loads((LCD_ASSETS_DIR / "interactive_specs.json").read_text())

    sim_cfg = sim_utils.SimulationCfg(dt=0.005, render_interval=2, device="cuda:0")
    sim = sim_utils.SimulationContext(sim_cfg)

    scene_cfg = build_scene_cfg(specs)
    scene = InteractiveScene(scene_cfg)

    # Lock H2 pelvis root in-memory via FixedJoint (preserves authored ArticulationRootAPI on pelvis)
    from pxr import Gf, UsdPhysics

    stage = sim.stage
    pelvis_path = "/World/envs/env_0/Robot/Geometry/pelvis"
    fixed_joint = UsdPhysics.FixedJoint.Define(stage, "/World/envs/env_0/Robot/pelvis_fixed_joint")
    fixed_joint.CreateBody1Rel().SetTargets([pelvis_path])
    fixed_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.98))
    fixed_joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    fixed_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    fixed_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    # Point overview camera at the workstation center (0.45, 0.0, 1.15)
    sim.reset()
    cam = scene["overview_cam"]
    cam.set_world_poses_from_view(
        eyes=torch.tensor([[1.45, -1.15, 1.85]], device=sim.device),
        targets=torch.tensor([[0.45, 0.0, 1.12]], device=sim.device),
    )

    robot = scene["robot"]
    product = scene["product"]
    fixture = scene["fixture"]

    init_robot_pos = robot.data.root_pos_w[0].detach().cpu().numpy().tolist()
    init_prod_pos = product.data.root_pos_w[0].detach().cpu().numpy().tolist()
    max_prod_speed = 0.0

    # Hold default joint targets
    default_joint_pos = robot.data.default_joint_pos.clone()

    for step in range(args_cli.num_steps):
        robot.set_joint_position_target(default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt=sim_cfg.dt)
        prod_vel = product.data.root_lin_vel_w[0].norm().item()
        max_prod_speed = max(max_prod_speed, prod_vel)

    final_robot_pos = robot.data.root_pos_w[0].detach().cpu().numpy().tolist()
    final_prod_pos = product.data.root_pos_w[0].detach().cpu().numpy().tolist()
    robot_drift_m = float(np.linalg.norm(np.array(final_robot_pos) - np.array(init_robot_pos)))
    prod_drift_m = float(np.linalg.norm(np.array(final_prod_pos) - np.array(init_prod_pos)))
    joints_finite = bool(torch.isfinite(robot.data.joint_pos).all().item())

    # Capture RGB image
    rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    img_path = out_dir / "overview.png"
    Image.fromarray(rgb).save(img_path)

    summary = {
        "status": "ok" if (joints_finite and robot_drift_m < 1e-3 and prod_drift_m < 0.05) else "warn",
        "num_steps": args_cli.num_steps,
        "robot_num_joints": int(robot.num_joints),
        "robot_num_bodies": int(robot.num_bodies),
        "robot_joints_finite": joints_finite,
        "robot_init_pos": init_robot_pos,
        "robot_final_pos": final_robot_pos,
        "robot_pelvis_drift_m": robot_drift_m,
        "fixture_num_joints": int(fixture.num_joints),
        "product_init_pos": init_prod_pos,
        "product_final_pos": final_prod_pos,
        "product_drift_m": prod_drift_m,
        "product_max_speed_mps": float(max_prod_speed),
        "overview_png": str(img_path),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print("=== STAGE 2 LCD + LOCKED-ROOT H2 VERIFICATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import sys, traceback
    exit_code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close()
    sys.exit(exit_code)
