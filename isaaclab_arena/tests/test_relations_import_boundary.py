# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests that the isaaclab_arena_relations package imports only its declared dependencies and runs without Arena or
Isaac Lab."""

import ast
import subprocess
import sys
from pathlib import Path

from isaaclab_arena.tests.utils.constants import TestConstants

PACKAGE_DIR = Path(TestConstants.repo_root) / "packages" / "isaaclab_arena_relations" / "isaaclab_arena_relations"
"""Folder of the isaaclab_arena_relations package."""

ALLOWED_NON_STANDARD_MODULES = (
    "isaaclab_arena_relations",
    "numpy",
    "rerun",
    "torch",
    "trimesh",
    "warp",
)
"""Modules outside the standard library that the package may import, with their submodules. They are the
dependencies in packages/isaaclab_arena_relations/pyproject.toml."""

_PLACEMENT_WITHOUT_ARENA_OR_ISAAC_LAB_SCRIPT = """
import sys

# Any import of Arena or Isaac Lab now raises ImportError.
sys.modules["isaaclab_arena"] = None
sys.modules["isaaclab"] = None

from isaaclab_arena_relations.object_placer import ObjectPlacer
from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
from isaaclab_arena_relations.placeable_object import PlaceableObject
from isaaclab_arena_relations.relations import IsAnchor, On
from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox
from isaaclab_arena_relations.utils.pose import Pose


class Box(PlaceableObject):
    def __init__(self, name, size_xyz):
        super().__init__()
        self.name = name
        self._bounding_box = AxisAlignedBoundingBox(min_point=(0.0, 0.0, 0.0), max_point=size_xyz)

    def get_bounding_box(self):
        return self._bounding_box


table = Box("table", (1.0, 1.0, 0.1))
table.add_relation(IsAnchor())
table.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
mug = Box("mug", (0.1, 0.1, 0.1))
mug.add_relation(On(table, clearance_m=0.01))

(result,) = ObjectPlacer(params=ObjectPlacerParams()).place(objects=[table, mug])
x, y, z = result.positions[mug]
assert result.success, result.validation_results
assert 0.0 <= x <= 0.9 and 0.0 <= y <= 0.9 and z >= 0.1, result.positions[mug]
"""


def _is_module_or_submodule(module: str, parent_module: str) -> bool:
    """Return whether a module is the parent module or one of its submodules."""
    return module == parent_module or module.startswith(parent_module + ".")


def _get_imported_modules(path: Path) -> set[str]:
    """Return the modules that a file imports by absolute name, at any scope."""
    imported_modules = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported_modules.add(node.module)
    return imported_modules


def _is_allowed_import(module: str) -> bool:
    """Return whether the package may import a module: a standard-library module or a declared dependency."""
    if module.partition(".")[0] in sys.stdlib_module_names:
        return True
    return any(_is_module_or_submodule(module, allowed_module) for allowed_module in ALLOWED_NON_STANDARD_MODULES)


def test_package_imports_only_its_dependencies():
    files = sorted(PACKAGE_DIR.rglob("*.py"))
    assert files, f"No Python files in {PACKAGE_DIR}"
    disallowed_imports = []
    for path in files:
        for module in sorted(_get_imported_modules(path)):
            if not _is_allowed_import(module):
                disallowed_imports.append(f"{path.relative_to(PACKAGE_DIR)} imports {module}")
    assert not disallowed_imports, "isaaclab_arena_relations imports modules it does not depend on:\n" + "\n".join(
        disallowed_imports
    )


def test_package_places_objects_without_arena_or_isaac_lab():
    result = subprocess.run(
        [TestConstants.python_path, "-c", _PLACEMENT_WITHOUT_ARENA_OR_ISAAC_LAB_SCRIPT],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
