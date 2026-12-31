# SPDX-License-Identifier: BSD-3-Clause
"""Check the aperture, insert and frame in the USD files consumed by the task."""

from pathlib import Path

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics


ASSETS = Path(__file__).resolve().parents[3] / "uwlab_assets/data/Props/NIST/KeyedPeg"


@pytest.mark.parametrize("variant", ["keyed", "plain"])
def test_board_frame_matches_insert_and_visual(variant):
    stage = Usd.Stage.Open(str(ASSETS / f"board_{variant}.usda"))
    insert = stage.GetPrimAtPath("/Asset/collisions/solid")
    assert insert.GetAttribute("newton:sdfMaxResolution").Get() == 256
    inner = np.asarray(UsdGeom.Mesh(insert).GetExtentAttr().Get()) * 1000.0
    np.testing.assert_allclose(inner, [[-35, -35, -30], [35, 35, 0]], atol=1e-4)

    # Each pair covers the full outside strip along its axis. The shorter pair
    # stops exactly at the long pair, so the seam creates no duplicate top.
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], False, True)
    for axis, suffix, lower, upper in [
        ("x", "minus", [-75, -75, -30], [-35, 75, 0]),
        ("x", "plus", [35, -75, -30], [75, 75, 0]),
        ("y", "minus", [-35, -75, -30], [35, -35, 0]),
        ("y", "plus", [-35, 35, -30], [35, 75, 0]),
    ]:
        slab = stage.GetPrimAtPath(f"/Asset/collisions/{axis}_{suffix}")
        assert slab.IsA(UsdGeom.Cube) and slab.HasAPI(UsdPhysics.CollisionAPI)
        extent = bounds.ComputeWorldBound(slab).ComputeAlignedRange()
        np.testing.assert_allclose(np.array([extent.GetMin(), extent.GetMax()]) * 1000, [lower, upper], atol=1e-4)
    visual = stage.GetPrimAtPath("/Asset/visuals/board")
    extent = bounds.ComputeWorldBound(visual).ComputeAlignedRange()
    np.testing.assert_allclose(np.array([extent.GetMin(), extent.GetMax()]) * 1000,
                               [[-75, -75, -30], [75, 75, 0]], atol=1e-4)


def test_key_fits_above_slot_floor_when_tip_is_seated():
    def vertices(name):
        stage = Usd.Stage.Open(str(ASSETS / f"{name}_keyed.usda"))
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Asset/collisions/solid"))
        return 1000 * np.asarray(mesh.GetPointsAttr().Get())

    rod = vertices("rod")
    board = vertices("board")
    key_bottom = rod[rod[:, 0] > 10, 2].min()
    slot_wall = board[np.isclose(board[:, 0], 12.5, atol=1e-4)]
    bore_floor = board[np.isclose(np.linalg.norm(board[:, :2], axis=1), 8.25, atol=1e-4), 2].min()
    seated_key_bottom = bore_floor + key_bottom - rod[:, 2].min()
    assert seated_key_bottom - slot_wall[:, 2].min() >= 0.5
