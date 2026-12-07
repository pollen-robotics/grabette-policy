"""Turn an `ObjectSpec` into MuJoCo geoms on an `MjsBody`.

Convention: the body origin is the centre of the object's footprint on the
table (z = 0 = the bottom of the object), so placing the body at (x, y, 0) in
the level frame L rests the object on the table. Sizes in specs are FULL
extents (box `size` = edge lengths, cylinder `height`, capsule `length` =
overall length including the hemispherical caps).
"""
import logging
import math

import mujoco
import numpy as np

from .spec import (
    BoxSpec,
    CapsuleSpec,
    CylinderSpec,
    MeshSpec,
    SphereSpec,
    TraySpec,
)

log = logging.getLogger(__name__)

# Contact parameters of the reference cube (stiff, torsional friction): applied
# to every free (dynamic) object so grasps behave like the real-cube tuning.
_FREE_CONTACT = dict(condim=4, solref=[0.005, 1], solimp=[0.98, 0.98, 0.001, 0.5, 2])


def _quat(angle: float, axis: tuple[float, float, float]) -> list[float]:
    """(w, x, y, z) for a rotation of `angle` about `axis`."""
    s = math.sin(angle / 2)
    return [math.cos(angle / 2), s * axis[0], s * axis[1], s * axis[2]]


def _geom(body, name, spec, gtype, size, pos, quat=None):
    g = body.add_geom(name=name, type=gtype, size=size, pos=pos,
                      rgba=spec.rgba, friction=spec.friction)
    if quat is not None:
        g.quat = quat
    if not spec.fixed:
        g.condim = _FREE_CONTACT["condim"]
        g.solref = _FREE_CONTACT["solref"]
        g.solimp = _FREE_CONTACT["solimp"]
    else:
        g.contype, g.conaffinity = 1, 1
    return g


def _distribute_mass(geoms, mass: float) -> None:
    for g in geoms:
        g.mass = mass / len(geoms)


def _add_tray(body, name: str, spec: TraySpec) -> list:
    """Splayed-wall tray: floor + 4 tilted walls (see tests/data reference XML).

    Walls are thin boxes of thickness `wall`, tilted so their top edge leans
    outward from the `base` rectangle (at floor level) to the `top` rectangle
    (at `height`).
    """
    bx, by = spec.base
    tx, ty = spec.top
    h, w = spec.height, spec.wall
    sy, sx = (ty - by) / 2, (tx - bx) / 2      # outward splay per side over `height`
    ay, ax = math.atan2(sy, h), math.atan2(sx, h)
    hy, hx = math.hypot(h, sy) / 2, math.hypot(h, sx) / 2  # slant half-lengths
    # (suffix, size, pos, quat); +y wall leans toward +y: rotation about x by -ay.
    parts = [
        ("base", [bx / 2, by / 2, w / 2], [0, 0, w / 2], None),
        ("wall_py", [tx / 2, w / 2, hy], [0, by / 2 + sy / 2, h / 2], _quat(-ay, (1, 0, 0))),
        ("wall_ny", [tx / 2, w / 2, hy], [0, -(by / 2 + sy / 2), h / 2], _quat(ay, (1, 0, 0))),
        ("wall_px", [w / 2, ty / 2, hx], [bx / 2 + sx / 2, 0, h / 2], _quat(ax, (0, 1, 0))),
        ("wall_nx", [w / 2, ty / 2, hx], [-(bx / 2 + sx / 2), 0, h / 2], _quat(-ax, (0, 1, 0))),
    ]
    return [_geom(body, f"{name}_{suffix}", spec, mujoco.mjtGeom.mjGEOM_BOX, size, pos, quat)
            for suffix, size, pos, quat in parts]


def _mesh_vertices(path, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Load a mesh file through MuJoCo; returns (verts (n,3) scaled, faces (m,3))."""
    tmp = mujoco.MjSpec()
    tmp.add_mesh(name="m", file=str(path)).scale = [scale] * 3
    model = tmp.compile()
    # MuJoCo re-centres meshes and aligns them to the principal inertia axes
    # (mesh_pos / mesh_quat); undo that to get vertices in the file's frame.
    quat = model.mesh_quat[0]
    verts = np.empty((model.nmeshvert, 3))
    for i, v in enumerate(model.mesh_vert):
        mujoco.mju_rotVecQuat(verts[i], v.astype(float), quat)
    return verts + model.mesh_pos[0], model.mesh_face.copy()


def _add_mesh(body, name: str, spec: MeshSpec, mjspec) -> list:
    if spec.source == "generate":
        raise NotImplementedError(
            "mesh generation backend not implemented (design §5.4); "
            "use shape primitives or source: file")
    if mjspec is None:
        raise ValueError("mesh objects need the owning MjSpec (add_object(..., mjspec=))")
    if spec.path is None:
        raise ValueError("mesh with source: file needs `path`")
    path = str(spec.path)
    if isinstance(spec.scale, dict):            # {height: metres}: fit the z extent
        v, _ = _mesh_vertices(path, 1.0)
        scale = spec.scale["height"] / float(np.ptp(v[:, 2]))
    else:
        scale = float(spec.scale)
    verts, faces = _mesh_vertices(path, scale)
    verts = verts - np.array([0, 0, verts[:, 2].min()])      # rest on z = 0

    try:
        import coacd
    except ImportError:
        coacd = None
    if coacd is None:
        log.info("mesh %s: coacd not installed, using the single convex hull", name)
        parts = [(verts, faces)]
    else:
        log.info("mesh %s: using CoACD convex decomposition", name)
        parts = [(np.asarray(v), np.asarray(f))
                 for v, f in coacd.run_coacd(coacd.Mesh(verts, faces))]

    geoms = []
    for i, (v, f) in enumerate(parts):
        mname = f"{name}_mesh{i}"
        mjspec.add_mesh(name=mname, uservert=np.asarray(v, float).ravel(),
                           userface=np.asarray(f, np.int32).ravel())
        g = _geom(body, f"{name}_{i}" if len(parts) > 1 else name, spec,
                  mujoco.mjtGeom.mjGEOM_MESH, [0, 0, 0], [0, 0, 0])
        g.meshname = mname
        geoms.append(g)
    return geoms


def add_object(body, name: str, spec, mjspec=None) -> None:
    """Add the geoms of `spec` to `body` (origin at the footprint centre)."""
    G = mujoco.mjtGeom
    if isinstance(spec, BoxSpec):
        hx, hy, hz = (s / 2 for s in spec.size)
        geoms = [_geom(body, name, spec, G.mjGEOM_BOX, [hx, hy, hz], [0, 0, hz])]
    elif isinstance(spec, CylinderSpec):
        geoms = [_geom(body, name, spec, G.mjGEOM_CYLINDER,
                       [spec.radius, spec.height / 2, 0], [0, 0, spec.height / 2])]
    elif isinstance(spec, SphereSpec):
        geoms = [_geom(body, name, spec, G.mjGEOM_SPHERE, [spec.radius, 0, 0],
                       [0, 0, spec.radius])]
    elif isinstance(spec, CapsuleSpec):
        half = spec.length / 2 - spec.radius       # half of the cylindrical segment
        geoms = [_geom(body, name, spec, G.mjGEOM_CAPSULE, [spec.radius, half, 0],
                       [0, 0, spec.length / 2])]
    elif isinstance(spec, TraySpec):
        geoms = _add_tray(body, name, spec)
    elif isinstance(spec, MeshSpec):
        geoms = _add_mesh(body, name, spec, mjspec)
    else:
        raise TypeError(f"unsupported object spec {type(spec).__name__}")
    _distribute_mass(geoms, spec.mass)
