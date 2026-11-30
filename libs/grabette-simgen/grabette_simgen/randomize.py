"""Per-episode visual randomization: lights, textures, distractors, camera jitter / mount.

Two phases, because textures and distractors add geometry (must happen before
compile) while lights and the camera are plain model fields:

  sample_randomization(cfg, scene, spec, rng) -> RandomizationSample   (pure, seeded)
  apply_to_spec(mjspec, rand, T_world_L)                               (before compile)
  apply_to_model(model, rand)                                          (after compile)

Reuses the cone-sampling helper of `openarm_gripette_simu.domain_randomization`
(not modified). Its `_randomize_*` functions draw from the rng themselves and
look lights up by name, so they do not fit "sample once, apply later"; the
apply side is reimplemented here.
"""
import colorsys
import logging
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np
from openarm_gripette_simu.domain_randomization import _sample_unit_vector_in_cone

from .frames import apply_cam0_mount
from .spec import (
    BoxSpec,
    CapsuleSpec,
    CylinderSpec,
    MeshSpec,
    RandomizeSpec,
    SphereSpec,
    TaskSpec,
    TraySpec,
)

log = logging.getLogger(__name__)

# Metres added to the distractor half-extent. 0.10 leaves room for the scripted
# gripper around avoided objects (pre-grasp 10 cm back along the approach; the
# thumb sits ~7 cm behind a grasped cube): at 0.02 distractors blocked ~18% of
# red-cube solves (task-6 sweep: 0.02 33/40, 0.05 36/40, 0.08 38/40, 0.10 40/40).
# Task 8b: at the steeper demo (medoid) fingertip grasp the open distal finger
# sweeps further from the cube than in Task 6; at 0.10 it landed on a distractor
# in 2/20 solves (seeds 1001, 1004), 0.12 / 0.14 / 0.16 -> 20/20 (seeds 1000-1019).
CLEARANCE_MARGIN = 0.12
# Metres added to the distractor's circumscribed radius around the hand's way (start ->
# pick -> place chords, `_hand_path_xy`; Task 11a fix round 1): the same 0.12 m, which is
# the warped demo path's bulge off its chord (up to ~24 % of a 0.3 m carry: ~7 cm) plus
# about half the gripper's width across its path (~5 cm). Seed 1001 (solve seed0 1000) had
# a 7.3 cm box 13.5 cm off the start -> cube chord: the reach hit it (gripper_blocked).
PATH_CLEARANCE = 0.12
MAX_TRIES = 50                   # placement attempts per distractor
CAMERA_NAME = "gripette_cam"
TEXTURE_KINDS = ("flat", "checker", "noise")
_DOWN = np.array([0.0, 0.0, -1.0])


@dataclass
class RandomizationSample:
    light_intensity: float
    light_dir: np.ndarray                       # unit vector, world frame (L is z-up)
    table_texture: dict | None                  # {kind, rgb1, rgb2, repeat} or None (= untouched)
    floor_texture: dict | None
    distractors: list[dict] = field(default_factory=list)   # {shape,size,rgba,x,y,yaw} in L
    dropped: list[dict] = field(default_factory=list)       # distractors that found no spot
    n_requested: int = 0
    camera_jitter: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # applied wrist-camera mount rotvec (deg, nominal optical frame; frames.apply_cam0_mount):
    # a measured unit mount + the rotation jitter
    camera_rot_deg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # textures.table: from_demos - the episode's look (realism.sample_look), else None
    look: dict | None = None


def footprint_halfext(ospec) -> tuple[float, float]:
    """Half-extents (hx, hy) of the object's axis-aligned footprint rectangle (own frame)."""
    if isinstance(ospec, BoxSpec):
        return ospec.size[0] / 2, ospec.size[1] / 2
    if isinstance(ospec, TraySpec):
        return ospec.top[0] / 2, ospec.top[1] / 2
    if isinstance(ospec, (CylinderSpec, SphereSpec)):
        return ospec.radius, ospec.radius
    if isinstance(ospec, CapsuleSpec):
        return ospec.radius, ospec.length / 2
    if isinstance(ospec, MeshSpec):
        return 0.1, 0.1     # extents unknown before loading: conservative guess
    raise TypeError(type(ospec))


def _dist_point_rect(px, py, cx, cy, yaw, hx, hy) -> float:
    """Distance from a point to an oriented rectangle (0 inside)."""
    c, s = math.cos(-yaw), math.sin(-yaw)
    dx, dy = px - cx, py - cy
    lx, ly = abs(c * dx - s * dy), abs(s * dx + c * dy)
    return math.hypot(max(lx - hx, 0.0), max(ly - hy, 0.0))


def _dist_point_segment(px, py, a, b) -> float:
    """Distance from a point to the segment a-b (xy)."""
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.array([px, py])
    ab = b - a
    t = 0.0 if not ab.any() else float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _hand_path_xy(spec: TaskSpec, scene) -> list[np.ndarray]:
    """The hand's way over the table (xy in L): the start pose, then the object of each
    `pick` and the target of each `place` of the solver, in order. Its chords approximate
    the planned (warped demo) path, which bulges up to ~24 % of a chord off it (Task 10f
    motion stats), see PATH_CLEARANCE."""
    pts = [np.asarray(scene.start_T_L, float)[:2, 3]]
    for call in spec.solver:
        (name, params), = call.items()
        obj = params.get("target") if name == "place" else params.get("object") if name == "pick" else None
        if obj is not None and obj in scene.poses:
            pts.append(np.asarray(scene.poses[obj][:2], float))
    return pts


def _sample_texture(rng: np.random.Generator) -> dict:
    kind = TEXTURE_KINDS[int(rng.integers(len(TEXTURE_KINDS)))]
    rgb1 = rng.uniform(0.1, 0.9, 3)
    rgb2 = rgb1 if kind == "flat" else rng.uniform(0.1, 0.9, 3)
    rep = int(rng.integers(1, 9))
    return dict(kind=kind, rgb1=rgb1.round(4).tolist(), rgb2=rgb2.round(4).tolist(),
                repeat=[rep, rep])


def _sample_distractor_shape(shapes, size_range, rng, muted: bool = False) -> dict:
    """muted (from_demos look): a plausible desk-object colour, HSV s 0.05-0.35, v 0.25-0.85
    (the prototype's), instead of any RGB in [0.1, 0.9]^3 (same number of draws)."""
    shape = shapes[int(rng.integers(len(shapes)))]
    size = float(rng.uniform(*size_range))
    if muted:
        h, s, v = rng.uniform(0, 1), rng.uniform(0.05, 0.35), rng.uniform(0.25, 0.85)
        rgb = np.array(colorsys.hsv_to_rgb(h, s, v))
    else:
        rgb = rng.uniform(0.1, 0.9, 3)
    return dict(shape=shape, size=size, rgba=[*rgb.round(4).tolist(), 1.0])


def sample_randomization(cfg: RandomizeSpec, scene, spec: TaskSpec,
                         rng: np.random.Generator, mounts=(), looks: dict | None = None) -> RandomizationSample:
    """Draw every random quantity for one episode. Deterministic in `rng`.

    mounts: the measured cam0 mount rotvecs (deg) of the rig's units
    (`Rig.cam0_mount_rotvec_deg.values()`). The episode's wrist-camera mount is one
    of them drawn uniformly (nominal if none), plus a uniform per-axis jitter of
    +-cfg.camera_rot_jitter_deg, drawn from a spawned child stream: the parent
    `rng` is left exactly as without camera noise.
    looks: the task's realism catalog (`realism.load_catalog`, Grounding.realism), needed
    by textures.table: from_demos. The look is drawn from a second child stream (the
    camera's stays the first child); its table extent bounds the distractors, drawn from a
    third child stream (muted colours), so the parent stream does not depend on the look."""
    lo, hi = cfg.lighting.intensity
    intensity = float(rng.uniform(lo, hi))
    light_dir = _sample_unit_vector_in_cone(
        _DOWN, math.radians(cfg.lighting.dir_jitter_deg), rng)

    table_tex = _sample_texture(rng) if cfg.textures.table == "procedural" else None
    floor_tex = _sample_texture(rng) if cfg.textures.floor == "procedural" else None
    look, crng = None, None
    if cfg.textures.table == "from_demos":
        if looks is None:
            raise ValueError("textures.table: from_demos needs the task's realism assets "
                             "(`simgen realism build`, Grounding.realism)")
        from .realism import sample_look
        from .scene import default_table_rect
        # crng: the camera child below (first spawn); drng: the distractors (Task 11b), so the
        # look's table extent (rejection sampling inside it) never shifts the parent stream,
        # i.e. the scene's later draws (the runner's style) do not depend on the look
        crng, lrng, drng = rng.spawn(3)
        look = sample_look(looks, lrng, hide_floor=cfg.textures.floor == "from_demos", mix=cfg.look_mix,
                           fallback_rect=default_table_rect(spec))
    else:
        drng = rng

    cam = rng.uniform(-cfg.camera_jitter_m, cfg.camera_jitter_m, 3) \
        if cfg.camera_jitter_m > 0 else np.zeros(3)

    # --- distractors: rejection sampling on the table -----------------------
    from .scene import default_table_rect       # local import: scene imports this module
    x0, x1, y0, y1 = default_table_rect(spec) if look is None else look["table_rect"]
    sx, sy = x1 - x0, y1 - y0
    dcfg = cfg.distractors
    n = int(drng.integers(dcfg.count[0], dcfg.count[1] + 1))
    start_xy = np.asarray(scene.start_T_L)[:2, 3]
    keep_out = []      # (cx, cy, yaw, hx, hy) rectangles of avoided task objects
    for name in dcfg.avoid:
        x, y, yaw = scene.poses[name]
        keep_out.append((x, y, yaw, *footprint_halfext(spec.objects[name])))
    path = _hand_path_xy(spec, scene)

    placed, dropped = [], []
    for _ in range(n):
        d = _sample_distractor_shape(dcfg.shapes, dcfg.size, drng, muted=look is not None)
        half = d["size"] / 2                      # max half-extent (box edge, cylinder/sphere diameter)
        clear = half + CLEARANCE_MARGIN
        reach = half * math.sqrt(2)               # circumscribed radius: bounds the yawed footprint
        if reach >= min(sx, sy) / 2:              # larger than the table: cannot fit
            dropped.append(d)
            continue
        for _try in range(MAX_TRIES):
            x = float(drng.uniform(x0 + reach, x1 - reach))
            y = float(drng.uniform(y0 + reach, y1 - reach))
            yaw = float(drng.uniform(-math.pi, math.pi))
            if math.hypot(x - start_xy[0], y - start_xy[1]) < clear:
                continue
            if any(_dist_point_rect(x, y, *k) < clear for k in keep_out):
                continue
            # off the hand's way: start -> pick -> place chords (`_hand_path_xy`)
            if any(_dist_point_segment(x, y, a, b) < reach + PATH_CLEARANCE for a, b in zip(path, path[1:])):
                continue
            # distractors must not touch each other either (circumscribed circles)
            if any(math.hypot(x - o["x"], y - o["y"])
                   < reach + o["size"] / 2 * math.sqrt(2) + CLEARANCE_MARGIN for o in placed):
                continue
            placed.append(dict(d, x=x, y=y, yaw=yaw))
            break
        else:
            dropped.append(d)
            log.debug("distractor dropped after %d tries: %s", MAX_TRIES, d)

    # --- wrist-camera mount: a measured unit + rotation jitter ---------------
    # Drawn from a child stream (Generator.spawn: derived from the parent's seed sequence,
    # deterministic, and it does NOT advance the parent), so every later draw of the
    # episode rng (e.g. the runner's style) is the same as without camera noise.
    mounts = [np.asarray(m, dtype=float) for m in mounts]
    rot = np.zeros(3)
    if mounts or cfg.camera_rot_jitter_deg > 0:
        crng = rng.spawn(1)[0] if crng is None else crng
        if mounts:
            rot = mounts[int(crng.integers(len(mounts)))].copy()
        if cfg.camera_rot_jitter_deg > 0:
            rot += crng.uniform(-cfg.camera_rot_jitter_deg, cfg.camera_rot_jitter_deg, 3)

    return RandomizationSample(
        light_intensity=intensity, light_dir=light_dir, table_texture=table_tex,
        floor_texture=floor_tex, distractors=placed, dropped=dropped, n_requested=n,
        camera_jitter=cam, camera_rot_deg=rot, look=look)


# --- apply -----------------------------------------------------------------

def _apply_texture(ms: mujoco.MjSpec, geom_name: str, tex: dict, tag: str) -> None:
    geom = ms.geom(geom_name)
    if geom is None:
        log.debug("no geom '%s': %s texture skipped", geom_name, tag)
        return
    name = f"simgen_{tag}_tex"
    kind = tex["kind"]
    kw = dict(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=128, height=128,
              rgb1=tex["rgb1"], rgb2=tex["rgb2"])
    if kind == "checker":
        kw["builtin"] = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    else:
        kw["builtin"] = mujoco.mjtBuiltin.mjBUILTIN_FLAT
    if kind == "noise":                           # flat base + random speckles of colour 2
        kw.update(mark=mujoco.mjtMark.mjMARK_RANDOM, random=0.3, markrgb=tex["rgb2"])
    ms.add_texture(**kw)
    mat = ms.add_material(name=f"simgen_{tag}_mat", texrepeat=tex["repeat"])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    geom.material = mat.name
    geom.rgba = [1.0, 1.0, 1.0, 1.0]              # let the texture show unmodulated


def _add_distractor(ms: mujoco.MjSpec, i: int, d: dict, T_world_L: np.ndarray) -> None:
    size, shape = d["size"], d["shape"]
    if shape == "box":
        gtype, gsize, z = mujoco.mjtGeom.mjGEOM_BOX, [size / 2] * 3, size / 2
    elif shape == "cylinder":
        gtype, gsize, z = mujoco.mjtGeom.mjGEOM_CYLINDER, [size / 2, size / 2, 0], size / 2  # radius, half-height
    else:
        gtype, gsize, z = mujoco.mjtGeom.mjGEOM_SPHERE, [size / 2, 0, 0], size / 2
    c, s = math.cos(d["yaw"]), math.sin(d["yaw"])
    T = np.array([[c, -s, 0, d["x"]], [s, c, 0, d["y"]], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    T = np.asarray(T_world_L) @ T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3]).ravel())
    # Static bodies: distractors are visual clutter and must not drift during an episode.
    body = ms.worldbody.add_body(name=f"distractor_{i}", pos=T[:3, 3].tolist(), quat=q.tolist())
    body.add_geom(name=f"distractor_{i}_geom", type=gtype, size=gsize, pos=[0, 0, z],
                  rgba=d["rgba"])


def apply_to_spec(ms: mujoco.MjSpec, rand: RandomizationSample,
                  T_world_L: np.ndarray | None = None) -> None:
    """Textures and distractors (geometry, before compile)."""
    T_world_L = np.eye(4) if T_world_L is None else T_world_L
    if rand.look is not None:
        from .realism import apply_to_spec as apply_look
        apply_look(ms, rand.look, T_world_L)
    if rand.table_texture is not None:
        _apply_texture(ms, "simgen_tabletop", rand.table_texture, "table")
    if rand.floor_texture is not None:
        _apply_texture(ms, "floor", rand.floor_texture, "floor")
    for i, d in enumerate(rand.distractors):
        _add_distractor(ms, i, d, T_world_L)


def apply_to_model(model: mujoco.MjModel, rand: RandomizationSample) -> None:
    """Lights, camera jitter and mount rotation (plain model fields, after compile).
    Applied once per model. With a look: its lights and texture data (realism.py)."""
    k = rand.light_intensity
    if rand.look is not None:
        from .realism import apply_to_model as apply_look
        apply_look(model, rand.look, k, rand.light_dir)
    else:
        model.vis.headlight.diffuse[:] = np.clip(model.vis.headlight.diffuse * k, 0, 1)
        model.vis.headlight.ambient[:] = np.clip(model.vis.headlight.ambient * k, 0, 1)
        for i in range(model.nlight):
            model.light_diffuse[i] = np.clip(model.light_diffuse[i] * k, 0, 1)
            if model.light_type[i] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
                model.light_dir[i] = rand.light_dir

    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA_NAME)
    if cam < 0:
        log.debug("camera '%s' not in model: camera jitter skipped", CAMERA_NAME)
    else:
        model.cam_pos[cam] += rand.camera_jitter
        # generated scenes only: a replay scene's real mount (SceneSample.cam0_mount_deg,
        # applied by scene.build_scene) never comes with a randomization
        if np.any(rand.camera_rot_deg):
            apply_cam0_mount(model, rand.camera_rot_deg, CAMERA_NAME)
