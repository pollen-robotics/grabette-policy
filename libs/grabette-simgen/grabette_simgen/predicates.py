"""Success predicates: `fn(model, data, idx, **params) -> bool`.

All predicates read kinematics from `data` (xpos / xipos / xmat / contacts), so
the caller must have run `mj_forward` / `mj_step` after setting the state.
"""
import mujoco
import numpy as np

from .registry import PREDICATES, register_predicate


def _com(model, data, idx, name: str) -> np.ndarray:
    """World-frame centre of mass of the object's body."""
    return data.xipos[idx.body[name]]


def _contact_pairs(data):
    """Yield (geom1, geom2) of every active contact."""
    for c in data.contact[:data.ncon]:
        yield int(c.geom1), int(c.geom2)


def _touching(data, geoms_a, geoms_b) -> bool:
    a, b = set(geoms_a), set(geoms_b)
    return any((g1 in a and g2 in b) or (g1 in b and g2 in a)
               for g1, g2 in _contact_pairs(data))


def _top_z(model, data, geoms) -> float:
    """Highest world z reached by the given geoms' axis-aligned boxes."""
    top = -np.inf
    for g in geoms:
        R = data.geom_xmat[g].reshape(3, 3)
        centre = data.geom_xpos[g] + R @ model.geom_aabb[g, :3]
        half = np.abs(R[2]) @ model.geom_aabb[g, 3:]
        top = max(top, centre[2] + half)
    return float(top)


def _container_rect(idx, container: str) -> tuple[float, float, float]:
    """(half_x, half_y, height) of the container's opening, in its body frame."""
    spec = idx.object_specs[container]
    if spec.shape == "tray":
        return spec.top[0] / 2, spec.top[1] / 2, spec.height
    if spec.shape == "box":
        return spec.size[0] / 2, spec.size[1] / 2, spec.size[2]
    raise ValueError(f"inside: container '{container}' has unsupported shape '{spec.shape}'")


@register_predicate("inside")
def inside(model, data, idx, object: str, container: str, margin: float = 0.005) -> bool:
    """Object COM inside the container's top rectangle (shrunk by `margin`) and below its rim."""
    hx, hy, h = _container_rect(idx, container)
    b = idx.body[container]
    # world -> container body frame (origin at the footprint centre, z up the wall)
    p = data.xmat[b].reshape(3, 3).T @ (_com(model, data, idx, object) - data.xpos[b])
    return bool(abs(p[0]) <= hx - margin and abs(p[1]) <= hy - margin and 0.0 < p[2] < h)


@register_predicate("on_top")
def on_top(model, data, idx, object: str, support: str) -> bool:
    """Object touches the support and its COM is above the support's highest point."""
    if not _touching(data, idx.geoms[object], idx.geoms[support]):
        return False
    return bool(_com(model, data, idx, object)[2] > _top_z(model, data, idx.geoms[support]))


@register_predicate("lifted")
def lifted(model, data, idx, object: str, height: float = 0.05) -> bool:
    """Object body origin is at least `height` above its spawn z."""
    return bool(data.xpos[idx.body[object]][2] - idx.spawn_z[object] >= height)


def _gripper_geoms(model, idx) -> list[int]:
    bodies = set(idx.gripper_bodies)
    return [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies]


@register_predicate("released")
def released(model, data, idx, object: str) -> bool:
    """No contact between the object and any gripper geom (true without a gripper)."""
    return not _touching(data, idx.geoms[object], _gripper_geoms(model, idx))


@register_predicate("settled")
def settled(model, data, idx, object: str, vel_below: float = 0.02) -> bool:
    """Object linear speed below `vel_below` (m/s)."""
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, idx.body[object], vel, 0)
    return bool(np.linalg.norm(vel[3:]) < vel_below)


@register_predicate("grasped")
def grasped(model, data, idx, object: str) -> bool:
    """Object touches both finger tips (false without a gripper)."""
    if idx.finger_tip_geoms is None:
        return False
    return all(_touching(data, idx.geoms[object], t) for t in idx.finger_tip_geoms)


def cap_angle_deg(model, data, cap: str = "cap") -> float:
    """The cap's angle (deg) on its hinge `<cap>_hinge`, relative to the bottle (the hinge is the
    cap body's joint in its bottle parent: bottle.build_bimanual_bottle_scene); 0 at spawn, not
    wrapped, POSITIVE = OPENING: the builder orients the hinge axis (0, 0, open_sign) by the
    demo's own twist direction (BottleGeom.open_sign)."""
    return float(np.degrees(data.qpos[model.jnt_qposadr[model.joint(f"{cap}_hinge").id]]))


@register_predicate("cap_angle")
def cap_angle(model, data, idx, cap: str = "cap", min_deg: float = 90.0) -> bool:
    """The cap has turned at least `min_deg` in its OPENING direction relative to the bottle (a
    tightening turn does not count). `idx` unused (the bottle scene names its hinge)."""
    return bool(cap_angle_deg(model, data, cap) >= min_deg)


def evaluate_success(spec, model, data, idx) -> tuple[bool, dict[str, bool]]:
    """Evaluate `spec.success.all` through the registry. Returns (all true, per-predicate).

    A call is `{name: {params}}` or the bare form `{name: value}`, where the value
    is the first positional parameter (e.g. `released: cube`).
    """
    detail: dict[str, bool] = {}
    results: list[bool] = []
    for call in spec.success.all:
        (name, params), = call.items()
        if name not in PREDICATES:
            raise KeyError(f"unknown predicate '{name}' (registered: {sorted(PREDICATES)})")
        fn = PREDICATES[name]
        if isinstance(params, dict):
            ok = bool(fn(model, data, idx, **params))
        else:
            ok = bool(fn(model, data, idx, params))
        results.append(ok)
        # repeated names get a unique key (inside, inside#2, ...); all() uses every call
        key, n = name, 2
        while key in detail:
            key, n = f"{name}#{n}", n + 1
        detail[key] = ok
    return all(results), detail
