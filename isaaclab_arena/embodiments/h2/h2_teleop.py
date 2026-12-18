# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Official continuous PICO 4 Ultra / OpenXR teleop pipeline for locked-root H2 Plus + Sharpa 22-DoF.

Controller mapping (aligned with official GR00T-E2E H2 continuous tracking + requested shortcuts):
- **Right A (PRIMARY_CLICK)**: Pure ``Play`` (latches current controller poses to live robot wrists
  with zero jump, then tracks 1:1 continuously with bounded slew rate; pressing A while already
  playing stays in Play without pausing).
- **Right B (SECONDARY_CLICK)**: ``Reset`` (resets LCD scene & robot to tucked ready pose and waits
  for ``A`` / ``Play``).
- **Left X (PRIMARY_CLICK)**: ``Disconnect`` (gracefully disconnects the active XR headset stream
  while keeping the desktop Isaac Sim window open).
- **Left / Right Trigger [0.0 .. 1.0]**: Smoothly close/open all 22 Sharpa joints of that hand along
  the STL-calibrated zero-interpenetration C-shape opposing pinch trajectory.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from isaacteleop.retargeters import TensorReorderer
from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource
from isaacteleop.retargeting_engine.interface import BaseRetargeter, OutputCombiner, RetargeterIOType, ValueInput
from isaacteleop.retargeting_engine.interface.retargeter_core_types import RetargeterIO
from isaacteleop.retargeting_engine.interface.tensor_group_type import OptionalType, TensorGroupType
from isaacteleop.retargeting_engine.tensor_types import (
    ControllerInput,
    ControllerInputIndex,
    DLDataType,
    NDArrayType,
    TransformMatrix,
)

from isaaclab_arena.assets.register import register_retargeter
from isaaclab_arena.assets.retargeter_library import RetargetterBase
from isaaclab_arena.embodiments.h2.h2_fixed_base import (
    H2_HAND_JOINT_NAMES,
    H2_LEFT_HAND_JOINT_NAMES,
    H2_RIGHT_HAND_JOINT_NAMES,
    SHARPA_CLOSED_C_RULES,
    SHARPA_OPEN_C_RULES,
)

# Default standing flange poses in ENV/WORLD frame (pos_xyz [m], quat_xyzw).
# Overridden dynamically by teleop_lcd_h2.py right after env.reset() via set_h2_teleop_home_poses().
DEFAULT_LEFT_HOME_POSE = np.array([0.04, 0.23, 1.30, 0.5, -0.5, -0.5, 0.5], dtype=np.float32)
DEFAULT_RIGHT_HOME_POSE = np.array([0.04, -0.23, 1.30, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)

_ACTIVE_NODES: dict[str, "H2ContinuousArmAndHandRetargeter"] = {}
_BUTTON_EVENTS: dict[str, bool] = {
    "play_a": False,
    "reset_b": False,
}


def set_h2_teleop_home_poses(left_pose_7d: np.ndarray, right_pose_7d: np.ndarray, *, reset_pose: bool = True) -> None:
    """Sync live flange poses (env/world frame, XYZW) into the active continuous retargeters."""
    global DEFAULT_LEFT_HOME_POSE, DEFAULT_RIGHT_HOME_POSE
    DEFAULT_LEFT_HOME_POSE = np.asarray(left_pose_7d, dtype=np.float32).copy()
    DEFAULT_RIGHT_HOME_POSE = np.asarray(right_pose_7d, dtype=np.float32).copy()
    if "left" in _ACTIVE_NODES:
        _ACTIVE_NODES["left"].set_home_pose(DEFAULT_LEFT_HOME_POSE, reset_pose=reset_pose)
    if "right" in _ACTIVE_NODES:
        _ACTIVE_NODES["right"].set_home_pose(DEFAULT_RIGHT_HOME_POSE, reset_pose=reset_pose)


def set_h2_teleop_active(active: bool) -> None:
    """Enable or pause continuous 1:1 arm tracking across left and right retargeters."""
    for node in _ACTIVE_NODES.values():
        node.set_active(active)


def pop_h2_controller_button_events() -> dict[str, bool]:
    """Return and clear rising-edge controller button shortcut events (A=Play, B=Reset)."""
    events = dict(_BUTTON_EVENTS)
    for k in _BUTTON_EVENTS:
        _BUTTON_EVENTS[k] = False
    return events


def build_sharpa_pose_vector(joint_names: list[str], rules: list[tuple[str, float]]) -> np.ndarray:
    vals = []
    for name in joint_names:
        matched = [v for pat, v in rules if re.fullmatch(pat, name)]
        vals.append(matched[0] if matched else 0.0)
    return np.asarray(vals, dtype=np.float32)


def get_default_open_c_hand_action() -> np.ndarray:
    """Return 44-D open C-shape hand joint targets in live H2_HAND_JOINT_NAMES order."""
    return build_sharpa_pose_vector(H2_HAND_JOINT_NAMES, SHARPA_OPEN_C_RULES)


class H2ContinuousArmAndHandRetargeter(BaseRetargeter):
    """Per-side official-style continuous SE3 arm + zero-interference C-pinch Sharpa retargeter.

    Matches official GR00T-E2E ``H2ResetAlignment`` behavior:
    - No Squeeze clutch required.
    - When ``active`` transitions to ``True`` (on ``Play`` / Right ``A``), the first valid
      controller pose is latched against the robot's current flange pose so motion starts
      with zero jump and follows 1:1 continuously with bounded per-step slew protection.
    - ``Trigger [0..1]`` smoothly closes/opens the 22 Sharpa hand joints along the
      zero-interpenetration C-shape opposing pinch trajectory.
    """

    def __init__(
        self,
        side: str,
        home_pose: np.ndarray,
        hand_joint_names: list[str],
        pos_scale: float = 1.0,
        max_linear_speed: float = 0.75,
        max_angular_speed: float = 3.0,
        control_dt: float = 1.0 / 60.0,
        name: str | None = None,
    ) -> None:
        self._side = side
        self._input_key = ControllersSource.LEFT if side == "left" else ControllersSource.RIGHT
        self._home_pose_init = np.asarray(home_pose, dtype=np.float32).copy()
        self._hand_joint_names = list(hand_joint_names)
        self._open_targets = build_sharpa_pose_vector(self._hand_joint_names, SHARPA_OPEN_C_RULES)
        self._closed_targets = build_sharpa_pose_vector(self._hand_joint_names, SHARPA_CLOSED_C_RULES)
        self._pos_scale = float(pos_scale)
        self._max_lin_step = float(max_linear_speed * control_dt)
        self._max_ang_step = float(max_angular_speed * control_dt)

        self._cur_pos = self._home_pose_init[:3].astype(np.float64).copy()
        self._cur_rot = self._safe_rot(self._home_pose_init[3:7])
        self._active = False
        self._aligned = False
        self._ctrl_origin_pos: np.ndarray | None = None
        self._ctrl_origin_rot_inv: Rotation | None = None
        self._arm_anchor_pos: np.ndarray = self._cur_pos.copy()
        self._arm_anchor_rot: Rotation = self._cur_rot
        self._last_hand = self._open_targets.copy()

        # Edge-detection states for controller shortcut buttons
        self._prev_primary = False
        self._prev_secondary = False

        super().__init__(name=name or f"h2_continuous_{side}")

    @staticmethod
    def _safe_rot(quat_xyzw: np.ndarray) -> Rotation:
        q = np.asarray(quat_xyzw, dtype=np.float64)
        n = float(np.linalg.norm(q))
        if not np.isfinite(n) or n < 1e-8:
            return Rotation.identity()
        return Rotation.from_quat(q / n)

    def input_spec(self) -> RetargeterIOType:
        return {self._input_key: OptionalType(ControllerInput())}

    def output_spec(self) -> RetargeterIOType:
        return {
            "ee_pose": TensorGroupType(
                f"{self._side}_ee_pose",
                [NDArrayType("pose", shape=(7,), dtype=DLDataType.FLOAT)],
            ),
            "hand_joints": TensorGroupType(
                f"{self._side}_hand_joints",
                [NDArrayType("joints", shape=(len(self._closed_targets),), dtype=DLDataType.FLOAT)],
            ),
        }

    def set_home_pose(self, home_pose: np.ndarray, *, reset_pose: bool = True) -> None:
        self._home_pose_init = np.asarray(home_pose, dtype=np.float32).copy()
        if reset_pose:
            self.reset()
        else:
            # Update anchor to live robot pose and re-latch controller origin on next frame
            self._cur_pos = self._home_pose_init[:3].astype(np.float64).copy()
            self._cur_rot = self._safe_rot(self._home_pose_init[3:7])
            self._arm_anchor_pos = self._cur_pos.copy()
            self._arm_anchor_rot = self._cur_rot
            self._aligned = False
            self._ctrl_origin_pos = None
            self._ctrl_origin_rot_inv = None

    def set_active(self, active: bool) -> None:
        if active and not self._active:
            # Entering Play: re-latch controller origin smoothly on first valid frame
            self._aligned = False
            self._ctrl_origin_pos = None
            self._ctrl_origin_rot_inv = None
            self._arm_anchor_pos = self._cur_pos.copy()
            self._arm_anchor_rot = self._cur_rot
        elif not active:
            self._aligned = False
            self._ctrl_origin_pos = None
            self._ctrl_origin_rot_inv = None
        self._active = bool(active)

    def reset(self) -> None:
        # Refresh targets in case SHARPA_*_RULES were reloaded
        self._open_targets = build_sharpa_pose_vector(self._hand_joint_names, SHARPA_OPEN_C_RULES)
        self._closed_targets = build_sharpa_pose_vector(self._hand_joint_names, SHARPA_CLOSED_C_RULES)
        self._cur_pos = self._home_pose_init[:3].astype(np.float64).copy()
        self._cur_rot = self._safe_rot(self._home_pose_init[3:7])
        self._aligned = False
        self._ctrl_origin_pos = None
        self._ctrl_origin_rot_inv = None
        self._arm_anchor_pos = self._cur_pos.copy()
        self._arm_anchor_rot = self._cur_rot
        self._last_hand = self._open_targets.copy()

    def _poll_shortcut_buttons(self, ctrl) -> None:
        raw_prim = float(ctrl[ControllerInputIndex.PRIMARY_CLICK])
        raw_sec = float(ctrl[ControllerInputIndex.SECONDARY_CLICK])
        prim = bool(np.isfinite(raw_prim) and raw_prim > 0.5)
        sec = bool(np.isfinite(raw_sec) and raw_sec > 0.5)

        if self._side == "right":
            # Right A = Play (pure Play), Right B = Reset
            if prim and not self._prev_primary:
                _BUTTON_EVENTS["play_a"] = True
            if sec and not self._prev_secondary:
                _BUTTON_EVENTS["reset_b"] = True

        self._prev_primary = prim
        self._prev_secondary = sec

    def _compute_fn(self, inputs: RetargeterIO, outputs: RetargeterIO, context) -> None:
        if context is not None and getattr(getattr(context, "execution_events", None), "reset", False):
            self.reset()

        ctrl = inputs[self._input_key]
        if not ctrl.is_none:
            self._poll_shortcut_buttons(ctrl)

            is_valid = bool(ctrl[ControllerInputIndex.GRIP_IS_VALID])
            raw_trig = float(ctrl[ControllerInputIndex.TRIGGER_VALUE])
            trigger = float(np.clip(raw_trig if np.isfinite(raw_trig) else 0.0, 0.0, 1.0))

            if self._active:
                self._last_hand = (
                    (1.0 - trigger) * self._open_targets + trigger * self._closed_targets
                ).astype(np.float32)

                if is_valid:
                    pos = np.asarray(ctrl[ControllerInputIndex.GRIP_POSITION], dtype=np.float64)
                    quat = np.asarray(ctrl[ControllerInputIndex.GRIP_ORIENTATION], dtype=np.float64)
                    qnorm = float(np.linalg.norm(quat))
                    if np.all(np.isfinite(pos)) and np.all(np.isfinite(quat)) and qnorm > 1e-6:
                        rot = Rotation.from_quat(quat / qnorm)
                        if not self._aligned:
                            # Official H2ResetAlignment capture on first valid active frame
                            self._aligned = True
                            self._ctrl_origin_pos = pos.copy()
                            self._ctrl_origin_rot_inv = rot.inv()
                            self._arm_anchor_pos = self._cur_pos.copy()
                            self._arm_anchor_rot = self._cur_rot
                        else:
                            desired_pos = self._arm_anchor_pos + self._pos_scale * (pos - self._ctrl_origin_pos)
                            disp = desired_pos - self._cur_pos
                            dist = float(np.linalg.norm(disp))
                            if dist > 0.0:
                                disp *= min(1.0, self._max_lin_step / dist)
                            self._cur_pos = self._cur_pos + disp

                            desired_rot = rot * self._ctrl_origin_rot_inv * self._arm_anchor_rot
                            rot_delta = (desired_rot * self._cur_rot.inv()).as_rotvec()
                            ang = float(np.linalg.norm(rot_delta))
                            if ang > 0.0:
                                rot_delta *= min(1.0, self._max_ang_step / ang)
                            self._cur_rot = Rotation.from_rotvec(rot_delta) * self._cur_rot

        q_out = self._cur_rot.as_quat().astype(np.float32)
        pose_out = np.concatenate([self._cur_pos.astype(np.float32), q_out])
        outputs["ee_pose"][0] = pose_out
        outputs["hand_joints"][0] = self._last_hand.copy()


def build_h2_continuous_controller_pipeline() -> OutputCombiner:
    """Build 58-D continuous controller pipeline for H2FixedBasePinkEmbodiment.

    Action order matches PinkInverseKinematicsActionCfg:
    [left_ee_pose(7), right_ee_pose(7), hand_joints_in_live_interleaved_order(44)] = 58-D.
    """
    controllers = ControllersSource(name="controllers")
    transform_input = ValueInput("world_T_anchor", TransformMatrix())
    transformed = controllers.transformed(transform_input.output(ValueInput.VALUE))

    left_ret = H2ContinuousArmAndHandRetargeter(
        side="left",
        home_pose=DEFAULT_LEFT_HOME_POSE,
        hand_joint_names=H2_LEFT_HAND_JOINT_NAMES,
        name="h2_left_continuous",
    )
    right_ret = H2ContinuousArmAndHandRetargeter(
        side="right",
        home_pose=DEFAULT_RIGHT_HOME_POSE,
        hand_joint_names=H2_RIGHT_HAND_JOINT_NAMES,
        name="h2_right_continuous",
    )
    _ACTIVE_NODES["left"] = left_ret
    _ACTIVE_NODES["right"] = right_ret

    left_node = left_ret.connect({ControllersSource.LEFT: transformed.output(ControllersSource.LEFT)})
    right_node = right_ret.connect({ControllersSource.RIGHT: transformed.output(ControllersSource.RIGHT)})

    left_ee_elems = ["l_px", "l_py", "l_pz", "l_qx", "l_qy", "l_qz", "l_qw"]
    right_ee_elems = ["r_px", "r_py", "r_pz", "r_qx", "r_qy", "r_qz", "r_qw"]
    left_hand_elems = list(H2_LEFT_HAND_JOINT_NAMES)
    right_hand_elems = list(H2_RIGHT_HAND_JOINT_NAMES)

    reorderer = TensorReorderer(
        input_config={
            "left_ee": left_ee_elems,
            "right_ee": right_ee_elems,
            "left_hand": left_hand_elems,
            "right_hand": right_hand_elems,
        },
        # CRITICAL: Output hand joints in H2_HAND_JOINT_NAMES (live articulation interleaved order)
        # so left/right fingers never cross-talk inside PinkInverseKinematicsAction!
        output_order=left_ee_elems + right_ee_elems + list(H2_HAND_JOINT_NAMES),
        name="h2_action_reorderer",
        input_types={
            "left_ee": "array",
            "right_ee": "array",
            "left_hand": "array",
            "right_hand": "array",
        },
    ).connect(
        {
            "left_ee": left_node.output("ee_pose"),
            "right_ee": right_node.output("ee_pose"),
            "left_hand": left_node.output("hand_joints"),
            "right_hand": right_node.output("hand_joints"),
        }
    )

    return OutputCombiner({"action": reorderer.output("output")})


# Keep backward-compatible aliases
H2ClutchedArmAndHandRetargeter = H2ContinuousArmAndHandRetargeter
build_h2_clutched_controller_pipeline = build_h2_continuous_controller_pipeline


@register_retargeter
class H2FixedPinkIsaacTeleopRetargeter(RetargetterBase):
    """Registers OpenXR continuous controller teleop for h2_fixed_pink in Arena."""

    device = "openxr"
    embodiment = "h2_fixed_pink"

    def get_pipeline_builder(self, embodiment: object) -> Callable:
        del embodiment
        return build_h2_continuous_controller_pipeline
