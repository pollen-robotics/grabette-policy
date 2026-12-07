"""Per-episode visual randomization: lights, textures, distractors, camera jitter / mount.

Two phases, because textures and distractors add geometry (must happen before
compile) while lights and the camera are plain model fields (the light rig of Task 11e adds
its lights before compile: MuJoCo's light count is fixed by the compile):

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

from . import names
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
CAMERA_NAME = names.WRIST_CAMERA
TEXTURE_KINDS = ("flat", "checker", "noise")
_DOWN = np.array([0.0, 0.0, -1.0])

# --- light rig (Task 11e, task.yaml lighting.rig) ---
# Cost cap: every shadow-casting light redraws its shadow map for each cube face of the wrist
# render (fisheye.py), so at most this many casters per episode.
MAX_SHADOW_LIGHTS = 2
LIGHT_PREFIX = "simgen_light_"      # rig light names: <prefix>key, <prefix>side<i>, <prefix>bounce
SPOT_EXPONENT = 1.0                 # spot falloff (cos^exponent within the cutoff; 11e: 2)
DIR_LIGHT_DIST = 1.5                # m: a directional light's position from the workspace centre
#                                     (MuJoCo centres its shadow map on the light's position)
# The look's headlight (realism.LOOK_LIGHT head_diffuse, a directional light along the camera
# axis) reaches the table top at about this incidence cosine (the wrist camera looks ~30-60 deg
# down, e.g. 0.55 at seed 1's start); the rig replaces it in the table's light budget.
HEADLIGHT_TABLE_COS = 0.55
_LUMA = np.array([0.299, 0.587, 0.114])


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
    # lighting.rig - the episode's light rig (sample_light_rig), else None
    lights: dict | None = None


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

    # --- light rig: its own child stream, spawned after every other one (Task 11e) ----------
    # Spawning does not advance the parent and the earlier children keep their index, so the
    # scene, distractor, camera, look and style draws are the same with or without the rig.
    lights = None
    if cfg.lighting.rig is not None:
        rig = cfg.lighting.rig
        target = np.mean(path, axis=0)               # workspace centre: mean of the hand's way
        # the hand's way in L: the start pose, then the pick / place objects on the table
        way = [np.asarray(scene.start_T_L, float)[:3, 3]] + [np.array([*p, 0.0]) for p in path[1:]]
        share = rig.dark_room.share if look is None else look["room"]["dark_share"]
        lights = sample_light_rig(rig, intensity, [*target, 0.0], way, share, rng.spawn(1)[0])

    return RandomizationSample(
        light_intensity=intensity, light_dir=light_dir, table_texture=table_tex,
        floor_texture=floor_tex, distractors=placed, dropped=dropped, n_requested=n,
        camera_jitter=cam, camera_rot_deg=rot, look=look, lights=lights)


def _kelvin_rgb(k: float) -> np.ndarray:
    """RGB in [0, 1] of a black body at k kelvin (Tanner Helland's fit, 1000-40000 K)."""
    t = k / 100.0
    r = 1.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592 / 255
    g = (99.4708025861 * math.log(t) - 161.1195681661) / 255 if t <= 66 \
        else 288.1221695283 * (t - 60) ** -0.0755148492 / 255
    b = 1.0 if t >= 66 else 0.0 if t <= 19 else (138.5177312231 * math.log(t - 10) - 305.0447927307) / 255
    return np.clip([r, g, b], 0.0, 1.0)


def light_tint(kelvin: float, ref_kelvin: float) -> np.ndarray:
    """Colour of a light at `kelvin` relative to white at `ref_kelvin` (the middle of the
    task's range: the camera's white balance), luminance 1 (the tint does not change exposure)."""
    c = _kelvin_rgb(kelvin) / _kelvin_rgb(ref_kelvin)
    return c / float(c @ _LUMA)


def _dist_to_way(p: np.ndarray, way: list) -> float:
    """Distance from point p to the polyline `way` (3D)."""
    d = np.linalg.norm(p - way[0])
    for a, b in zip(way, way[1:]):
        ab = b - a
        t = 0.0 if not ab.any() else float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
        d = min(d, float(np.linalg.norm(p - (a + t * ab))))
    return float(d)


def sample_light_rig(cfg, exposure: float, target_L, way_L, dark_share: float,
                     rng: np.random.Generator) -> dict:
    """One episode's light rig (spec.LightRigSpec). JSON-able; deterministic in `rng` (the
    same draws whatever is switched on or drawn: every light draws all its values). Positions /
    directions are in L; way_L: the hand's way (start, pick, place points).

    Room regime (Task 11f): dark with probability `dark_share` (the look's real dark-room share):
    cfg.dark_room's ambient, spot_prob and spot distances replace the bright-room ones; the
    skybox is dimmed by the look's dark_sky (apply_to_model). A spot lamp is moved out along its
    direction (1 cm steps) until it is at least cfg.lamp_min_dist_m from the hand's way and the
    workspace centre.

    The nominal look light puts E_nom = LOOK_LIGHT head_ambient + key_diffuse + head_diffuse x
    HEADLIGHT_TABLE_COS on the (upward) table top. With the rig the headlight's diffuse is off
    (apply_to_model: a light from the camera reaches the table but hardly the housing in front
    of the lens) and the rig puts ambient (a share `cfg.ambient` of the total) + sum over the
    lights on of diffuse x sin(elevation) (a spot is aimed at the workspace centre: its
    falloff there is 1); the diffuse levels (key weight 1, side weights drawn) are scaled so
    that this is cfg.table_light x exposure x E_nom. The bounce light shines upwards, so it
    never reaches the table top."""
    from .realism import LOOK_LIGHT
    dark = bool(rng.random() < dark_share)
    reg = cfg.dark_room if dark else cfg   # ambient, key elevation, spot_prob, spot_distance_m of the regime
    e_nom = LOOK_LIGHT["head_ambient"] + LOOK_LIGHT["key_diffuse"] + LOOK_LIGHT["head_diffuse"] * HEADLIGHT_TABLE_COS
    e_table = cfg.table_light * (cfg.dark_room.table_light if dark else 1.0) * exposure * e_nom
    ambient = float(rng.uniform(*reg.ambient)) * e_table
    ref_k = sum(cfg.color_temp_k) / 2
    target = np.asarray(target_L, float)
    way = [np.asarray(p, float) for p in way_L] + [target]
    lights, n_shadow = [], 0
    for i in range(1 + cfg.side_lights):
        key = i == 0
        el = float(rng.uniform(*(reg.key_elevation_deg if key else cfg.side_elevation_deg)))
        az = float(rng.uniform(-180.0, 180.0))
        on = key or bool(rng.random() < cfg.side_on_prob)
        shadow = key or bool(rng.random() < cfg.shadow_prob)
        spot = bool(rng.random() < reg.spot_prob)
        dist = float(rng.uniform(*reg.spot_distance_m))
        cutoff = float(rng.uniform(*cfg.spot_cutoff_deg))
        weight = 1.0 if key else float(rng.uniform(*cfg.side_weight))
        kelvin = float(rng.uniform(*cfg.color_temp_k))
        specular = float(rng.uniform(*cfg.specular))
        castshadow = on and shadow and n_shadow < MAX_SHADOW_LIGHTS
        n_shadow += castshadow
        e, a = math.radians(el), math.radians(az)
        u = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])  # towards it
        if spot:      # a lamp keeps its distance from the hand (no hot spot on the gripper)
            while _dist_to_way(target + dist * u, way) < cfg.lamp_min_dist_m:
                dist += 0.01
        else:
            dist = DIR_LIGHT_DIST
        lights.append({"name": LIGHT_PREFIX + ("key" if key else f"side{i - 1}"), "on": on,
                       "type": "spot" if spot else "directional", "elevation_deg": el, "azimuth_deg": az,
                       "pos": (target + dist * u).tolist(), "dir": (-u).tolist(), "cutoff_deg": cutoff,
                       "weight": weight, "kelvin": kelvin, "specular": specular, "castshadow": castshadow})
    reach = sum(x["weight"] * math.sin(math.radians(x["elevation_deg"])) for x in lights if x["on"])
    scale = (e_table - ambient) / reach          # > 0: the ambient share is < 1 (LightRigSpec)
    for x in lights:
        # not clipped to [0, 1] (unlike the legacy scene-light path, which still clips): the table's
        # light budget must hold for low lamps; OpenGL clamps the final colour only
        x["diffuse"] = (scale * x["weight"] * light_tint(x["kelvin"], ref_k)).tolist() if x["on"] else [0.0] * 3
    strength = float(rng.uniform(*cfg.bounce))
    up = _sample_unit_vector_in_cone(-_DOWN, math.radians(cfg.bounce_tilt_deg), rng)
    return {"dark_room": dark, "sky_scale": cfg.dark_room.sky_scale if dark else 1.0, "ambient": ambient, "exposure": exposure, "table_light": e_table,
            "target": target.tolist(),
            "lights": lights, "bounce": {"name": LIGHT_PREFIX + "bounce", "strength": strength,
                                         "dir": up.tolist()}}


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
    if rand.lights is not None:
        _add_light_rig(ms, rand, T_world_L)


def _table_rgb(ms: mujoco.MjSpec, rand: RandomizationSample) -> np.ndarray:
    """Mean colour (0-1) of the table top the camera sees: the look's cloth (as its table slab),
    the procedural texture, else the table box."""
    if rand.look is not None:
        from .realism import look_images
        return look_images(rand.look)[0].reshape(-1, 3).mean(0) / 255.0
    if rand.table_texture is not None:
        return (np.asarray(rand.table_texture["rgb1"]) + rand.table_texture["rgb2"]) / 2
    return np.asarray(ms.geom("simgen_tabletop").rgba[:3], float)


def _add_light_rig(ms: mujoco.MjSpec, rand: RandomizationSample, T_world_L: np.ndarray) -> None:
    """The episode's light rig (sample_light_rig) replaces the scene's own lights (switched
    off): its key / side lights (an off one: active false, zero diffuse) and the bounce fill
    (diffuse = strength x the table's mean colour x the table's light, no shadow)."""
    L = rand.lights
    T = np.asarray(T_world_L, float)
    for light in ms.lights:
        light.active = False
    for x in L["lights"]:
        spot = x["type"] == "spot"
        ms.worldbody.add_light(
            name=x["name"], active=x["on"], castshadow=x["castshadow"],
            type=mujoco.mjtLightType.mjLIGHT_SPOT if spot else mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=(T[:3, :3] @ x["pos"] + T[:3, 3]).tolist(), dir=(T[:3, :3] @ x["dir"]).tolist(),
            diffuse=x["diffuse"], specular=[x["specular"]] * 3, ambient=[0.0] * 3,
            cutoff=x["cutoff_deg"], exponent=SPOT_EXPONENT,
            # a lamp: inverse-square falloff, 1 at the workspace centre (the gripper above the
            # table, nearer the lamp, receives more than the table)
            attenuation=[0.0, 0.0, 1.0 / float(np.linalg.norm(np.subtract(x["pos"], L["target"]))) ** 2]
            if spot else [1.0, 0.0, 0.0])
    b = L["bounce"]
    ms.worldbody.add_light(
        name=b["name"], active=True, castshadow=False, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=(T[:3, 3] + T[:3, :3] @ L["target"]).tolist(), dir=(T[:3, :3] @ b["dir"]).tolist(),
        diffuse=(b["strength"] * L["table_light"] * _table_rgb(ms, rand)).tolist(),
        specular=[0.0] * 3, ambient=[0.0] * 3)


def apply_to_model(model: mujoco.MjModel, rand: RandomizationSample) -> None:
    """Lights, camera jitter and mount rotation (plain model fields, after compile).
    Applied once per model. With a look: its lights and texture data (realism.py).
    With a light rig (rand.lights; its lights were added by apply_to_spec): the model's lights
    are left as compiled, the headlight ambient is the rig's, its diffuse and specular are off
    (the diffuse is in the rig's table light budget, sample_light_rig); a dark-room episode
    dims the look's skybox by its dark_sky."""
    k = rand.light_intensity
    rig = rand.lights is not None
    if rand.look is not None:
        from .realism import apply_to_model as apply_look
        dim = rand.look["room"]["dark_sky"] * rand.lights["sky_scale"] if rig and rand.lights["dark_room"] else 1.0
        apply_look(model, rand.look, k, rand.light_dir, scene_lights=not rig, sky_scale=dim)
    elif not rig:
        model.vis.headlight.diffuse[:] = np.clip(model.vis.headlight.diffuse * k, 0, 1)
        model.vis.headlight.ambient[:] = np.clip(model.vis.headlight.ambient * k, 0, 1)
        for i in range(model.nlight):
            model.light_diffuse[i] = np.clip(model.light_diffuse[i] * k, 0, 1)
            if model.light_type[i] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
                model.light_dir[i] = rand.light_dir
    if rig:
        model.vis.headlight.ambient[:] = rand.lights["ambient"]
        model.vis.headlight.diffuse[:] = 0.0
        model.vis.headlight.specular[:] = 0.0

    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA_NAME)
    if cam < 0:
        log.debug("camera '%s' not in model: camera jitter skipped", CAMERA_NAME)
    else:
        model.cam_pos[cam] += rand.camera_jitter
        # generated scenes only: a replay scene's real mount (SceneSample.cam0_mount_deg,
        # applied by scene.build_scene) never comes with a randomization
        if np.any(rand.camera_rot_deg):
            apply_cam0_mount(model, rand.camera_rot_deg, CAMERA_NAME)
