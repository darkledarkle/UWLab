# SPDX-License-Identifier: BSD-3-Clause
"""Generate the keyed insertion pair and its round control as self-contained NIST USDs.

Run with the project interpreter. Geometry is specified in millimetres, then stored
in metres. The rod origin is its axial midpoint. The board origin is the hole centre
on the top face. Both have Z up, a +X key/slot, and grip flats normal to Y.
"""

import argparse
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "source/uwlab_assets/data/Props/NIST/KeyedPeg"
ROD_RADIUS, ROD_LENGTH = 8.0, 52.0
TIP, KEY_LENGTH, KEY_WIDTH, KEY_REACH = 6.0, 20.0, 5.0, 12.0
FLAT_WIDTH, FLAT_LENGTH = 12.0, 18.0
BOARD_WIDTH, BOARD_HEIGHT = 150.0, 30.0
INSERT_WIDTH = 70.0  # Cook the aperture at the original SDF pitch.
HOLE_RADIUS, HOLE_DEPTH = 8.25, 28.0
SLOT_WIDTH, SLOT_DEPTH, SLOT_REACH = 6.0, 22.75, 12.5
CHAMFER = 0.4  # 45 degrees, on the hole and slot mouth only
CIRCLE_SEGMENTS = 128
COLORS = {
    "board": (0.23, 0.53, 0.77),
    "slot": (0.96, 0.52, 0.10),
    "rod": (0.62, 0.66, 0.72),
    "key": (0.96, 0.52, 0.10),
}


def polar_directions():
    """Include exact profile junctions so polygonization never rounds a key corner."""
    angles = list(np.arange(CIRCLE_SEGMENTS) * (2 * np.pi / CIRCLE_SEGMENTS))
    for radius, width, reach in (
        (ROD_RADIUS, KEY_WIDTH, KEY_REACH),
        (HOLE_RADIUS, SLOT_WIDTH, SLOT_REACH),
        (HOLE_RADIUS + CHAMFER, SLOT_WIDTH + 2 * CHAMFER, SLOT_REACH + CHAMFER),
    ):
        for angle in (np.arcsin(width / (2 * radius)), np.arctan2(width / 2, reach)):
            angles.extend([angle, -angle])
    flat = np.arcsin(FLAT_WIDTH / (2 * ROD_RADIUS))
    angles.extend([flat, -flat, np.pi - flat, np.pi + flat])
    angles = np.unique(np.round(np.mod(angles, 2 * np.pi), 12))
    return np.column_stack((np.cos(angles), np.sin(angles)))


def keyed_profile(directions, radius, width, reach):
    """The radial envelope of the union of the bore/shaft and one rectangular slot/key."""
    dx, dy = directions.T
    with np.errstate(divide="ignore"):
        extension = np.minimum(reach / dx, (width / 2) / abs(dy))
    return np.maximum(radius, extension)


class Surface:
    """Boundary of a solid made from ordered cross-sections with a shared angular sampling."""

    def __init__(self, directions):
        self.directions = directions
        self.vertices = []
        self.lookup = {}
        self.faces = []
        self.labels = []

    def vertex(self, point):
        key = tuple(np.round(point, 9))
        if key not in self.lookup:
            self.lookup[key] = len(self.vertices)
            self.vertices.append(key)
        return self.lookup[key]

    def ring(self, radius, z):
        xy = self.directions * np.broadcast_to(radius, len(self.directions))[:, None]
        return [self.vertex((x, y, z)) for x, y in xy]

    def face(self, a, b, c, label):
        if a != b and a != c and b != c:
            self.faces.append((a, b, c))
            self.labels.append(label)

    def band(self, ring_a, ring_b, labels):
        for i, label in enumerate(np.broadcast_to(labels, len(ring_a))):
            j = (i + 1) % len(ring_a)
            self.face(ring_a[i], ring_a[j], ring_b[j], label)
            self.face(ring_a[i], ring_b[j], ring_b[i], label)

    def cap(self, ring, z, label, up):
        centre = self.vertex((0.0, 0.0, z))
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            self.face(centre, a if up else b, b if up else a, label)


def rod(keyed):
    directions = polar_directions()
    surface = Surface(directions)
    bottom = -ROD_LENGTH / 2
    key_radius = keyed_profile(directions, ROD_RADIUS, KEY_WIDTH, KEY_REACH) if keyed else ROD_RADIUS
    flat_radius = np.minimum(ROD_RADIUS, (FLAT_WIDTH / 2) / np.maximum(abs(directions[:, 1]), 1e-12))
    rings = [
        surface.ring(ROD_RADIUS, bottom),
        surface.ring(ROD_RADIUS, bottom + TIP),
        surface.ring(key_radius, bottom + TIP),
        surface.ring(key_radius, bottom + TIP + KEY_LENGTH),
        surface.ring(ROD_RADIUS, bottom + TIP + KEY_LENGTH),
        surface.ring(ROD_RADIUS, -bottom - FLAT_LENGTH),
        surface.ring(flat_radius, -bottom - FLAT_LENGTH),
        surface.ring(flat_radius, -bottom),
    ]
    protrudes = np.broadcast_to(np.asarray(key_radius) > ROD_RADIUS + 1e-8, len(directions))
    colors = np.where(protrudes | np.roll(protrudes, -1), "key", "rod")
    surface.cap(rings[0], bottom, "rod", up=False)
    for i, label in enumerate(("rod", "key", colors, "key", "rod", "rod", "rod")):
        surface.band(rings[i], rings[i + 1], label)
    surface.cap(rings[-1], -bottom, "rod", up=True)
    return surface


def board(keyed, width=BOARD_WIDTH):
    directions = polar_directions()
    surface = Surface(directions)
    outer = width / (2 * np.max(abs(directions), axis=1))
    core = np.full(len(directions), HOLE_RADIUS)
    mouth = core + CHAMFER
    if keyed:
        core = keyed_profile(directions, HOLE_RADIUS, SLOT_WIDTH, SLOT_REACH)
        mouth = keyed_profile(directions, HOLE_RADIUS + CHAMFER, SLOT_WIDTH + 2 * CHAMFER, SLOT_REACH + CHAMFER)
    rings = [
        surface.ring(outer, -BOARD_HEIGHT),
        surface.ring(outer, 0),
        surface.ring(mouth, 0),
        surface.ring(core, -CHAMFER),
        surface.ring(core, -SLOT_DEPTH),
        surface.ring(HOLE_RADIUS, -SLOT_DEPTH),
        surface.ring(HOLE_RADIUS, -HOLE_DEPTH),
    ]
    protrudes = core > HOLE_RADIUS + 1e-8
    colors = np.where(protrudes | np.roll(protrudes, -1), "slot", "board")
    surface.cap(rings[0], -BOARD_HEIGHT, "board", up=False)
    for i, label in enumerate(("board", "board", colors, colors, "slot", "board")):
        surface.band(rings[i], rings[i + 1], label)
    surface.cap(rings[-1], -HOLE_DEPTH, "board", up=True)
    return surface


def write_mesh(stage, path, vertices, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    used, remapped = np.unique(faces.reshape(-1), return_inverse=True)
    points = vertices[used]
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0).tolist()), Gf.Vec3f(*points.max(axis=0).tolist())])
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(remapped.astype(np.int32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def board_frame(stage):
    """Four solid slabs meet the central insert at its vertical outer faces."""
    span = (BOARD_WIDTH - INSERT_WIDTH) / 2
    offset = (BOARD_WIDTH + INSERT_WIDTH) / 4
    for sign, suffix in ((-1, "minus"), (1, "plus")):
        for axis, centre, size in (
            ("x", (sign * offset, 0), (span, BOARD_WIDTH)),
            ("y", (0, sign * offset), (INSERT_WIDTH, span)),
        ):
            box = UsdGeom.Cube.Define(stage, f"/Asset/collisions/{axis}_{suffix}")
            box.CreateSizeAttr(1.0)
            box.AddTranslateOp().Set(Gf.Vec3d(*centre, -BOARD_HEIGHT / 2) * 0.001)
            box.AddScaleOp().Set(Gf.Vec3f(*size, BOARD_HEIGHT) * 0.001)
            box.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            UsdPhysics.CollisionAPI.Apply(box.GetPrim())


def write_asset(path, surface, is_rod, collision_surface=None):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(not is_rod)
    if is_rod:
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.061)
    vertices = np.asarray(surface.vertices, dtype=np.float32) * np.float32(0.001)
    faces = np.asarray(surface.faces, dtype=np.int32)
    labels = np.asarray(surface.labels)
    for label in sorted(set(labels)):
        mesh = write_mesh(stage, f"/Asset/visuals/{label}", vertices, faces[labels == label])
        rgb = Gf.Vec3f(*COLORS[label])
        mesh.CreateDisplayColorAttr([rgb])
        material = UsdShade.Material.Define(stage, f"/Asset/Looks/{label}")
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Preview"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    # The board uses a separate small closed insert to preserve the SDF pitch.
    # The full-width visual surface has no seam at the insert boundary.
    if not is_rod:
        board_frame(stage)
        vertices = np.asarray(collision_surface.vertices, dtype=np.float32) * np.float32(0.001)
        faces = np.asarray(collision_surface.faces, dtype=np.int32)
    mesh = write_mesh(stage, "/Asset/collisions/solid", vertices, faces)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    collider = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(collider)
    UsdPhysics.MeshCollisionAPI.Apply(collider).CreateApproximationAttr(UsdPhysics.Tokens.none)
    collider.CreateAttribute("newton:sdfMaxResolution", Sdf.ValueTypeNames.Int).Set(256)
    stage.GetRootLayer().Save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for keyed, suffix in ((True, "keyed"), (False, "plain")):
        for shape in (rod, board):
            path = args.output / f"{shape.__name__}_{suffix}.usda"
            write_asset(path, shape(keyed), shape is rod, board(keyed, INSERT_WIDTH) if shape is board else None)
            print(path)


if __name__ == "__main__":
    main()
