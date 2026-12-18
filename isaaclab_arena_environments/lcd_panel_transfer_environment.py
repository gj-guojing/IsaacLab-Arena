# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena environment for thin LCD panel bimanual transfer with locked-root Unitree H2 Plus + Sharpa."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment


@dataclass
class LcdPanelTransferEnvironmentCfg(ArenaEnvironmentCfg):
    """Configure the LCD panel bimanual transfer environment."""

    embodiment: str = "h2_fixed_joint"
    teleop_device: str | None = None
    episode_length_s: float = 30.0


@register_environment
class LcdPanelTransferEnvironment(ArenaEnvironmentFactory[LcdPanelTransferEnvironmentCfg]):
    """Locked-root H2 Plus + Sharpa 22-DoF on the unmodified LCD workstation."""

    name: str = "lcd_panel_transfer"
    _legacy_argparse_cfg_type = LcdPanelTransferEnvironmentCfg

    def build(self, cfg: LcdPanelTransferEnvironmentCfg) -> IsaacLabArenaEnvironment:
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.utils.pose import Pose
        from isaaclab_arena_environments.lcd_panel.lcd_assets import (
            load_lcd_specs,
            make_factory_warehouse_background,
            make_lcd_fixture_object,
            make_lcd_product_object,
            make_lcd_table_object,
            make_lcd_tray_object,
        )
        from isaaclab_arena_environments.lcd_panel.lcd_pick_place_task import LcdPickPlaceTask

        specs = load_lcd_specs()
        factory_bg = make_factory_warehouse_background(specs)
        table = make_lcd_table_object(specs)
        tray = make_lcd_tray_object(specs)
        fixture = make_lcd_fixture_object(specs)
        product = make_lcd_product_object(specs)

        assert cfg.embodiment in (
            "h2_fixed_joint",
            "h2_fixed_pink",
        ), f"Invalid H2 embodiment '{cfg.embodiment}'. Expected 'h2_fixed_joint' or 'h2_fixed_pink'."

        embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(enable_cameras=cfg.enable_cameras)
        # Stand H2 upright on the factory floor (z=1.055 clears sole-to-floor penetration) at x=-0.10
        embodiment.set_initial_pose(Pose(position_xyz=(-0.10, 0.0, 1.055), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))

        teleop_device = (
            self.device_registry.get_device_by_name(cfg.teleop_device)() if cfg.teleop_device is not None else None
        )

        scene = Scene(assets=[factory_bg, table, tray, fixture, product])
        task = LcdPickPlaceTask(product=product, specs=specs, episode_length_s=cfg.episode_length_s)

        def _configure_snappy_60hz(env_cfg):
            from isaaclab_physx.physics import PhysxCfg

            # 120 Hz physics, 60 Hz control, 1 render per control step (no 2x redundant renders)
            env_cfg.sim.dt = 1.0 / 120.0
            env_cfg.decimation = 2
            env_cfg.sim.render_interval = 2
            # Activate scene-level PhysX CCD & tighter contact/friction tolerances so the 3.8 mm thin
            # LCD panel (which already authors physxRigidBody:enableCCD=True) never tunnels/wedges into Tray.
            if isinstance(env_cfg.sim.physics, PhysxCfg):
                env_cfg.sim.physics.enable_ccd = True
                env_cfg.sim.physics.enable_stabilization = True
                env_cfg.sim.physics.min_position_iteration_count = 8
                env_cfg.sim.physics.bounce_threshold_velocity = 0.2
                env_cfg.sim.physics.friction_offset_threshold = 0.01
                env_cfg.sim.physics.friction_correlation_distance = 0.005
            return env_cfg

        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=scene,
            task=task,
            teleop_device=teleop_device,
            env_cfg_callback=_configure_snappy_60hz,
        )
