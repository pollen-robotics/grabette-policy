"""The "from_demos" look (Task 11a): scene appearance built from the real demos.

`simgen realism build` (realism_build.py) writes, next to the task's grounding file, a
REALISM_DIR with one ASSET SET per recording session (`index.json` lists them):

  <set>/table.png     the real tablecloth (mosaic of the wrist frames, holes filled along
                      the cloth's own tile lattice) covering exactly `table_rect`, in the
                      session's reference L, RES m/px, columns +x, rows -y (top row = y1)
  <set>/panorama.jpg  the room as an equirect panorama of that L (azimuth 0 = +x, towards
                      +y; top row = +z)
  <set>/look.json     table_rect [x0, x1, y0, y1] (L, m; each edge estimated from the demos
                      or the task.yaml fallback, see `table_rect_source`), object_rgba
                      (estimated from the demo frames), tone (per-channel camera gain that
                      matches the real wrist frames' mean), vignette (the real lens'
                      brightness vs off-axis angle), build statistics and provenance

A scene with `environment.randomize.textures.table: from_demos` draws one look per episode
plus mild jitter (`sample_look`, from its own child rng stream): a source of the task's
`look_mix` (Task 11b: real asset sets, or the CC0 library of texture_library.py, whose
table tile repeats at its physical size over task.yaml's table and whose room is an HDRI
tone-mapped into the real sets' brightness range), then an asset within it. Its scene gets:
* a textured visual quad (mesh with explicit texture coordinates) QUAD_LIFT above the
  table top over `table_rect`, on a visual slab of that extent coloured like the cloth's
  mean (the table's sides); the colliding table box keeps task.yaml's extent, invisible
  (scene.build_scene: the visual extent does not change the physics);
* the scene skybox replaced by the panorama (SKY_M: compiled skybox face pixel ->
  direction, checked by test_realism), the floor hidden when `textures.floor: from_demos`
  (the room panorama shows past the table edge instead);
* LOOK_LIGHT lighting (x the episode's intensity draw), the objects' demo colours;
* the full-frame fisheye wrist camera (fisheye.py) with `camera_gain` = vignette x tone.
The texture data is written into the compiled model (`model.tex_data`) before any renderer
exists. Everything a look draws is a JSON-able dict (recorded in the dataset meta).
The catalog, the set images and the camera gains are cached per process by path
(`functools.lru_cache`): a process that rebuilds the assets must `cache_clear()` them
(realism_build does), else it keeps serving the old ones.
"""
import colorsys
import functools
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

REALISM_DIR = "realism"
INDEX = "index.json"
VERSION = 1
RES = 0.002                    # table texture metres per pixel
SKY_N = 512                    # skybox face size of the floating scene (512 x 3072 texture)
# compiled skybox face f, pixel (column a, row b) in normalized [-1, 1] coords -> world
# direction ~ SKY_M[f] @ [a, b, 1] (MuJoCo face order; calibrated on renders of a coded sky in
# the Task 11a prototype, p95 0.27 deg, = these signed permutations; test_realism checks it)
SKY_M = np.array([
    [[0, 0, 1], [1, 0, 0], [0, -1, 0]],      # +x
    [[0, 0, -1], [-1, 0, 0], [0, -1, 0]],    # -x
    [[1, 0, 0], [0, -1, 0], [0, 0, 1]],      # +z
    [[1, 0, 0], [0, 1, 0], [0, 0, -1]],      # -z
    [[1, 0, 0], [0, 0, -1], [0, -1, 0]],     # -y
    [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],     # +y
], dtype=float)
# Nominal lighting of the look (the real table is evenly lit): a weak headlight + the scene's
# directional key light, no specular sheen (prototype values), x the episode's intensity draw
LOOK_LIGHT = {"head_diffuse": 0.25, "head_ambient": 0.30, "key_diffuse": 0.55, "key_specular": 0.1}
VIGNETTE_FROM_DEG = 70.0       # the real vignette is applied beyond this off-axis angle only
# Lens / sensor softness of the wrist camera (Task 11b fix round 1): Gaussian sigma in render
# pixels (960x720). The renders were 2.2x (green-box look) to 3.3x (library) sharper than the
# real frames (variance of the Laplacian, 480x360 final frames, central 70 %: real 106-110,
# pilot_v6 sim 191-347); sigma 1.1 brings the green-box look to the real level (offline sweep).
# Measured on face-density-1 renders; fisheye.lens_blur_sigma converts it for coarser faces.
LENS_BLUR_PX = 1.1
QUAD_LIFT = 0.0002             # textured quad above the table box top (no z-fighting)
# mild per-episode jitter (prototype): table texture and panorama ...
JITTER = {"bright": 0.10, "contrast": 0.10, "hue_deg": 6.0, "sat": 0.12}
# ... and the objects' demo colours (HSV)
OBJECT_JITTER = {"hue_deg": 3.0, "sat": 0.08, "val": 0.08}
NAMES = {"tex": "simgen_look_table_tex", "mat": "simgen_look_table_mat",
         "mesh": "simgen_look_table_mesh", "geom": "simgen_look_table", "slab": "simgen_look_table_slab"}


def realism_dir(grounding_file: Path) -> Path:
    return Path(grounding_file).parent / REALISM_DIR


@functools.lru_cache(maxsize=4)
def load_catalog(root: str) -> dict:
    """{"root", "version", "sets": [look.json of each set + "name"]} of a REALISM_DIR."""
    r = Path(root)
    idx = json.loads((r / INDEX).read_text())
    if idx.get("version") != VERSION:
        raise ValueError(f"{r / INDEX}: version {idx.get('version')} != {VERSION}; rerun `simgen realism build`")
    sets = [dict(json.loads((r / n / "look.json").read_text()), name=n) for n in idx["sets"]]
    return {"root": str(r), "version": VERSION, "sets": sets}


# --- per-episode draw -----------------------------------------------------------------------

def _jitter_params(rng: np.random.Generator) -> dict:
    j = JITTER
    return {"bright": float(rng.uniform(-j["bright"], j["bright"])),
            "contrast": float(rng.uniform(-j["contrast"], j["contrast"])),
            "hue_deg": float(rng.uniform(-j["hue_deg"], j["hue_deg"])),
            "sat": float(rng.uniform(-j["sat"], j["sat"]))}


def _jitter_rgba(rgba, rng: np.random.Generator) -> list[float]:
    h, s, v = colorsys.rgb_to_hsv(*rgba[:3])
    j = OBJECT_JITTER
    h = (h + rng.uniform(-j["hue_deg"], j["hue_deg"]) / 360.0) % 1.0
    s = float(np.clip(s * (1 + rng.uniform(-j["sat"], j["sat"])), 0, 1))
    v = float(np.clip(v * (1 + rng.uniform(-j["val"], j["val"])), 0, 1))
    return [round(float(c), 4) for c in colorsys.hsv_to_rgb(h, s, v)] + [float(rgba[3])]


def _by_real_episodes(sets: list[dict], rng: np.random.Generator) -> dict:
    """One of `sets`, drawn in proportion to its real episodes (look.json `real_episodes`, the
    session's share of the real data; uniform if absent)."""
    w = np.array([float(x.get("real_episodes", 1)) for x in sets])
    return sets[int(rng.choice(len(w), p=w / w.sum()))]


@functools.lru_cache(maxsize=4)
def real_ranges(root: str) -> dict:
    """Brightness range of the real asset sets (Task 11b), the targets of the library looks:
    table texture mean grey [min, max] and max grey std over the sets' table.png; room
    panorama band mean grey [min, max] (texture_library.band_weights) over their panorama.jpg,
    x the set's room sky_gain (Task 11f: the bright room)."""
    from .texture_library import band_weights, grey
    tm, ts, sm = [], [], []
    for s in load_catalog(root)["sets"]:
        g = grey(read_rgb(Path(root) / s["name"] / "table.png"))
        tm.append(float(g.mean()))
        ts.append(float(g.std()))
        p = grey(read_rgb(Path(root) / s["name"] / "panorama.jpg"))
        sm.append(float((p * band_weights(*p.shape)).sum()) * room_of(s, load_catalog(root))["sky_gain"])
    return {"table_level": [min(tm), max(tm)], "table_std_max": max(ts), "sky_level": [min(sm), max(sm)]}


# a set's room tone (Task 11f, look.json "room", realism_build.room_tone); a set without one
ROOM_DEFAULT = {"sky_gain": 1.0, "dark_share": 0.0, "dark_sky": 1.0}


def room_of(s: dict | None, catalog: dict) -> dict:
    """{sky_gain, dark_share, dark_sky} of set  (None: a library look: its room level is drawn in
    the real bright-room range, gain 1; the sets' dark-room share by real episodes). A set without
    its own dark_sky borrows the median of the others' (1.0 if none)."""
    rooms = [(x.get("room") or {}, float(x.get("real_episodes", 1))) for x in catalog["sets"]]
    skies = [r["dark_sky"] for r, _ in rooms if r.get("dark_sky") is not None]
    dark_sky = float(np.median(skies)) if skies else 1.0
    if s is None:
        w = np.array([n for _, n in rooms])
        share = float(np.dot([r.get("dark_share", 0.0) for r, _ in rooms], w) / w.sum())
        return {"sky_gain": 1.0, "dark_share": round(share, 4), "dark_sky": dark_sky}
    r = s.get("room") or {}
    return {"sky_gain": float(r.get("sky_gain", 1.0)), "dark_share": float(r.get("dark_share", 0.0)),
            "dark_sky": float(r["dark_sky"]) if r.get("dark_sky") is not None else dark_sky}


def sample_look(catalog: dict, rng: np.random.Generator, hide_floor: bool, mix: dict | None = None,
                fallback_rect=None) -> dict:
    """One episode's look. JSON-able; deterministic in `rng`.

    mix: {source name: LookSourceSpec} (task.yaml `look_mix`, Task 11b); a source is drawn by
    weight, then within it:
    * real sets (`sets`): one drawn by its real episodes (`_by_real_episodes`); its table
      texture + extent, panorama, tone, object colours;
    * the CC0 library (`library: true`, texture_library.py): a table surface and a room drawn
      independently (uniform); the table at an exposure drawn in TABLE_EXPOSURE (its own
      brightness kept), the room at a brightness drawn within the real panoramas' range
      (`real_ranges`), turned by a random azimuth; table extent = task.yaml's
      `fallback_rect`, the lens vignette of the task's own set (the first), tone 1.
    None = one source holding every set (the Task 11a draw, same rng use). Then mild jitter of
    the table texture and the panorama, and the objects' colours jittered: an object the
    drawn set has no colour for (a library look; a session whose object has another colour,
    e.g. the blue tray of s3) takes the colour of a set that has one, drawn by real episodes."""
    from .spec import LookSourceSpec
    sets = {s["name"]: s for s in catalog["sets"]}
    if mix is None:
        mix = {"real": LookSourceSpec(weight=1.0, sets=list(sets))}
    names = list(mix)
    src = names[0]
    if len(names) > 1:
        w = np.array([mix[n].weight for n in names])
        src = names[int(rng.choice(len(w), p=w / w.sum()))]
    spec = mix[src]
    if spec.sets:
        missing = [n for n in spec.sets if n not in sets]
        if missing:
            raise ValueError(f"look_mix source '{src}': no asset set {missing} in {catalog['root']} "
                             f"(sets {sorted(sets)}); rerun `simgen realism build`")
        s = _by_real_episodes([sets[n] for n in spec.sets], rng)
        look = {"set": s["name"], "library": None, "table_rect": list(s["table_rect"]),
                "vignette_set": s["name"], "tone": [float(v) for v in s["tone"]], "room": room_of(s, catalog)}
        own = s["object_rgba"]
    else:
        from .texture_library import TABLE_EXPOSURE, library_dir, load_library
        lib = load_library(str(library_dir()))
        rr = real_ranges(catalog["root"])
        t = lib["tables"][int(rng.integers(len(lib["tables"])))]
        r = lib["rooms"][int(rng.integers(len(lib["rooms"])))]
        look = {"set": None, "library": {
                    "dir": lib["dir"], "table": t["id"], "table_size_m": list(t["size_m"]),
                    "table_exposure": round(float(rng.uniform(*TABLE_EXPOSURE)), 3),
                    "table_std_max": round(rr["table_std_max"], 2), "room": r["id"],
                    "sky_level": round(float(rng.uniform(*rr["sky_level"])), 2),
                    "sky_yaw_deg": round(float(rng.uniform(-180.0, 180.0)), 2)},
                "table_rect": [float(v) for v in fallback_rect],
                "vignette_set": catalog["sets"][0]["name"], "tone": [1.0, 1.0, 1.0],
                "room": room_of(None, catalog)}
        own = {}
    table_j, sky_j = _jitter_params(rng), _jitter_params(rng)
    rgba = {}
    for name in sorted({n for x in catalog["sets"] for n in x["object_rgba"]}):
        c = own.get(name)
        if c is None:
            c = _by_real_episodes([x for x in catalog["sets"] if name in x["object_rgba"]], rng)["object_rgba"][name]
        rgba[name] = _jitter_rgba(c, rng)
    return {"root": catalog["root"], "source": src, **look, "hide_floor": bool(hide_floor),
            "object_rgba": rgba, "table_jitter": table_j, "sky_jitter": sky_j}


def jitter_image(img: np.ndarray, j: dict) -> np.ndarray:
    """Brightness / contrast (about the mean), hue shift and saturation of `_jitter_params`."""
    x = img.astype(np.float32)
    m = float(x.mean())
    x = ((x - m) * (1 + j["contrast"]) + m) * (1 + j["bright"])
    hsv = cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + j["hue_deg"] / 2) % 180            # OpenCV hue: 2 deg units
    hsv[..., 1] = np.clip(hsv[..., 1] * (1 + j["sat"]), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


# --- assets -> textures ---------------------------------------------------------------------

def read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def equirect_lookup(pano: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Bilinear lookup of an equirect panorama (azimuth 0 = +x towards +y, top row = +z) at
    unit directions d (..., 3)."""
    ph, pw = pano.shape[:2]
    az = np.arctan2(d[..., 1], d[..., 0])
    el = np.arcsin(np.clip(d[..., 2], -1, 1))
    mx = ((az + np.pi) / (2 * np.pi) * pw - 0.5).astype(np.float32)
    my = ((np.pi / 2 - el) / np.pi * ph - 0.5).astype(np.float32)
    mx = np.where(mx < 0, mx + pw, mx)
    wrapped = np.concatenate([pano, pano[:, :2]], axis=1)      # azimuth seam
    return cv2.remap(wrapped, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def sky_faces(pano: np.ndarray, n: int = SKY_N) -> np.ndarray:
    """(6n, n, 3) skybox texture data (faces stacked in MuJoCo order) of the panorama, world
    axes = the panorama's L axes."""
    s = (np.arange(n) + 0.5) / n * 2 - 1
    a, b = np.meshgrid(s, s)                                   # a: column, b: row
    p = np.stack([a, b, np.ones_like(a)], -1)
    out = []
    for M in SKY_M:
        d = p @ M.T
        out.append(equirect_lookup(pano, d / np.linalg.norm(d, axis=-1, keepdims=True)))
    return np.concatenate(out, axis=0)


@functools.lru_cache(maxsize=8)
def set_images(root: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(table texture (h, w, 3), skybox data (6 SKY_N, SKY_N, 3)) of an asset set, uint8 RGB."""
    d = Path(root) / name
    return read_rgb(d / "table.png"), sky_faces(read_rgb(d / "panorama.jpg"))


@functools.lru_cache(maxsize=4)
def _library_images(lib_dir: str, table: str, exposure: float, std_max: float, size_m: float, room: str,
                    sky_level: float, yaw_deg: float) -> tuple[np.ndarray, np.ndarray]:
    from .texture_library import room_ldr, table_tile
    return (table_tile(lib_dir, table, exposure, std_max, size_m),
            sky_faces(room_ldr(lib_dir, room, sky_level, yaw_deg)))


def look_images(look: dict) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """(table texture, skybox data, texture repeats (u along +x, v along -y) over the table
    extent) of a look, before jitter: a real set's table.png covers its extent once; a
    library tile repeats every `table_size_m`."""
    L = look.get("library")
    if L is None:
        tab, sky = set_images(look["root"], look["set"])
        return tab, sky, (1.0, 1.0)
    tab, sky = _library_images(L["dir"], L["table"], L["table_exposure"], L["table_std_max"],
                               float(L["table_size_m"][0]), L["room"], L["sky_level"], L["sky_yaw_deg"])
    x0, x1, y0, y1 = look["table_rect"]
    return tab, sky, ((x1 - x0) / L["table_size_m"][0], (y1 - y0) / L["table_size_m"][1])


@functools.lru_cache(maxsize=8)
def camera_gain(root: str, vignette_set: str, tone: tuple, cam, width: int, height: int) -> np.ndarray:
    """(height, width, 3) float32 camera gain: the real vignette of `vignette_set` (normalized
    at VIGNETTE_FROM_DEG, applied beyond it) x the per-channel `tone`. `cam`: the KB8 camera
    at width x height (rig.Rig.camera)."""
    from .fisheye import layout
    s = next(x for x in load_catalog(root)["sets"] if x["name"] == vignette_set)
    th = layout(cam, width, height).theta_deg
    deg, g = np.asarray(s["vignette"]["theta_deg"], float), np.asarray(s["vignette"]["gain"], float)
    g0 = np.interp(VIGNETTE_FROM_DEG, deg, g)
    vig = np.where(th > VIGNETTE_FROM_DEG, np.clip(np.interp(th, deg, g) / g0, 0.0, 1.0), 1.0)
    return (vig[..., None] * np.asarray(tone, float)[None, None, :]).astype(np.float32)


# --- scene ------------------------------------------------------------------------------------

def apply_to_spec(ms: mujoco.MjSpec, look: dict, T_world_L: np.ndarray) -> None:
    """Geometry of the look (before compile): the textured table quad (texture data written
    by `apply_to_model`), the table box's side colour, the skybox size, the hidden floor."""
    T = np.asarray(T_world_L, float)
    if not np.allclose(T[:3, :3], np.eye(3), atol=1e-9):
        raise NotImplementedError("from_demos look: the panorama assumes L axes = world axes")
    x0, x1, y0, y1 = look["table_rect"]
    tab, _, (ru, rv) = look_images(look)
    h, w = tab.shape[:2]
    ms.add_texture(name=NAMES["tex"], type=mujoco.mjtTexture.mjTEXTURE_2D, width=w, height=h,
                   builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[0.5, 0.5, 0.5], rgb2=[0.5, 0.5, 0.5])
    mat = ms.add_material(name=NAMES["mat"], specular=0.0, shininess=0.0, reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = NAMES["tex"]
    # quad in L at z = QUAD_LIFT; texture coordinate (u, v) = (0, 0) at the texture's first
    # stored pixel (top-left of table.png = (x0, y1)), u along +x, v along -y; a library tile
    # repeats (ru, rv) times (the texture wraps)
    ms.add_mesh(name=NAMES["mesh"], inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
                uservert=[x0, y1, 0, x1, y1, 0, x1, y0, 0, x0, y0, 0],
                usertexcoord=[0, 0, ru, 0, ru, rv, 0, rv], userface=[0, 3, 2, 0, 2, 1])
    ms.worldbody.add_geom(name=NAMES["geom"], type=mujoco.mjtGeom.mjGEOM_MESH, meshname=NAMES["mesh"],
                          material=NAMES["mat"], pos=(T[:3, 3] + [0, 0, QUAD_LIFT]).tolist(),
                          contype=0, conaffinity=0, mass=0, density=0, rgba=[1, 1, 1, 1])
    # the colliding table box (scene.build_scene: task.yaml's extent) is hidden; a visual slab
    # of the look's extent, coloured like the cloth's mean, shows the table's sides
    from .scene import TABLE_THICKNESS
    ms.geom("simgen_tabletop").rgba = [0, 0, 0, 0]
    ms.worldbody.add_geom(name=NAMES["slab"], type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0,
                          size=[(x1 - x0) / 2, (y1 - y0) / 2, TABLE_THICKNESS / 2], mass=0, density=0,
                          pos=(T[:3, 3] + [(x0 + x1) / 2, (y0 + y1) / 2, -TABLE_THICKNESS / 2]).tolist(),
                          rgba=[*(tab.reshape(-1, 3).mean(0) / 255.0).tolist(), 1.0])
    for t in ms.textures:
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            t.builtin = mujoco.mjtBuiltin.mjBUILTIN_FLAT
            t.width, t.height = SKY_N, 6 * SKY_N
    if look["hide_floor"]:
        floor = ms.geom("floor")
        if floor is not None:
            floor.material, floor.rgba = "", [0, 0, 0, 0]


def apply_to_model(model: mujoco.MjModel, look: dict, intensity: float, light_dir: np.ndarray,
                   scene_lights: bool = True, sky_scale: float = 1.0) -> None:
    """Lights (LOOK_LIGHT x intensity, the key light's direction) and the texture data
    (jittered table texture and panorama skybox x the look's room sky_gain x sky_scale), after
    compile. scene_lights False (a light rig, Task 11e, set the model's lights): only the
    headlight is set here. sky_scale: the rig's dark-room dimming (Task 11f)."""
    k = intensity
    model.vis.headlight.diffuse[:] = LOOK_LIGHT["head_diffuse"] * k
    model.vis.headlight.ambient[:] = LOOK_LIGHT["head_ambient"] * k
    model.vis.headlight.specular[:] = 0.0
    for i in range(model.nlight if scene_lights else 0):
        model.light_diffuse[i] = LOOK_LIGHT["key_diffuse"] * k
        model.light_specular[i] = LOOK_LIGHT["key_specular"]
        if model.light_type[i] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
            model.light_dir[i] = light_dir
    tab, sky, _ = look_images(look)
    tab, sky = jitter_image(tab, look["table_jitter"]), jitter_image(sky, look["sky_jitter"])
    g = look.get("room", ROOM_DEFAULT)["sky_gain"] * sky_scale
    if g != 1.0:
        sky = np.clip(np.rint(sky.astype(np.float32) * g), 0, 255).astype(np.uint8)
    n_sky = 0
    for i in range(model.ntex):
        adr, w, h, c = model.tex_adr[i], model.tex_width[i], model.tex_height[i], model.tex_nchannel[i]
        if model.texture(i).name == NAMES["tex"]:
            data = tab
        elif model.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            data, n_sky = sky, n_sky + 1
        else:
            continue
        if data.shape != (h, w, 3) or c != 3:
            raise ValueError(f"texture {model.texture(i).name}: data {data.shape} vs model {(h, w, c)}")
        model.tex_data[adr:adr + w * h * c] = data.reshape(-1)
    if n_sky != 1:
        raise ValueError(f"from_demos look: expected one skybox texture, found {n_sky}")
