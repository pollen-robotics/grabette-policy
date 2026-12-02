"""Typed task spec (`task.yaml`) and loader. Unknown keys are errors everywhere."""
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import predicates, skills  # noqa: F401  (register built-ins)
from .registry import PREDICATES, SKILLS


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- objects ---------------------------------------------------------------

class DetectSpec(_Model):
    """How grounding measures the object in the real wrist images (localize.py).
    color: HSV threshold around the object's `rgba` (boxes only for now)."""
    method: Literal["color"]


class _ObjectBase(_Model):
    mass: float = 0.05
    rgba: list[float] = [0.5, 0.5, 0.5, 1.0]
    friction: list[float] = [0.8, 0.01, 0.001]
    fixed: bool = False
    detect: DetectSpec | None = None


class BoxSpec(_ObjectBase):
    shape: Literal["box"]
    size: list[float]  # half-extents convention is decided by the scene builder


class CylinderSpec(_ObjectBase):
    shape: Literal["cylinder"]
    radius: float
    height: float


class SphereSpec(_ObjectBase):
    shape: Literal["sphere"]
    radius: float


class CapsuleSpec(_ObjectBase):
    shape: Literal["capsule"]
    radius: float
    length: float


class TraySpec(_ObjectBase):
    shape: Literal["tray"]
    base: list[float]  # [x, y] inner floor size
    top: list[float]   # [x, y] rim size (splayed walls)
    height: float
    wall: float


class MeshSpec(_ObjectBase):
    shape: Literal["mesh"]
    source: Literal["file", "generate"]
    path: Path | None = None      # source == file
    prompt: str | None = None     # source == generate
    image: Path | None = None     # source == generate (optional reference)
    scale: float | dict[str, float] = 1.0  # uniform factor or {height: metres}


ObjectSpec = Annotated[
    BoxSpec | CylinderSpec | SphereSpec | CapsuleSpec | TraySpec | MeshSpec,
    Field(discriminator="shape"),
]


# --- placement -------------------------------------------------------------

class UniformPlacement(_Model):
    x: tuple[float, float]
    y: tuple[float, float]
    yaw_deg: tuple[float, float]


class FixedPlacement(_Model):
    x: float
    y: float
    yaw_deg: float


class PlacementSpec(_Model):
    """Exactly one of from_grounding / uniform / fixed."""
    from_grounding: Literal["object_pose", "target_pose"] | None = None
    uniform: UniformPlacement | None = None
    fixed: FixedPlacement | None = None
    inflate: float = 1.0
    min_distance: dict[str, float] = {}

    @model_validator(mode="after")
    def _exactly_one_mode(self):
        n = sum(v is not None for v in (self.from_grounding, self.uniform, self.fixed))
        if n != 1:
            raise ValueError(
                "placement needs exactly one of from_grounding / uniform / fixed")
        return self


# --- environment -----------------------------------------------------------

class TableSpec(_Model):
    size: list[float]
    height_from_grounding: bool = False


class DarkRoomSpec(_Model):
    """The dark-room regime of the light rig (Task 11f): the room lights off, the scene lit by
    near lamps; the real camera's auto-exposure then shows a darker room and a brighter gripper
    housing at the same table brightness. Per episode with the look's real dark-room share
    (look.json "room", realism_build.room_tone; `share` when the scene has no demo look). The
    skybox is dimmed by the look's dark_sky; these ranges replace the bright-room ones (a low key
    lamp: from above, the gripper's own body shadows its housing)."""
    share: float = 0.0
    # the table top's light relative to the bright room's (the camera's auto-exposure keeps the
    # table as bright in the dark room: real s1 table centre 160 dark vs 156 bright)
    table_light: float = 1.2
    # the skybox's dark-room dimming = the look's dark_sky (the real room band's dark / bright
    # ratio) x this: the sim's band also shows table, which the room light does not dim (s1 calibration)
    sky_scale: float = 0.65
    ambient: tuple[float, float] = (0.45, 0.7)
    key_elevation_deg: tuple[float, float] = (25.0, 55.0)       # a desk lamp beside the table
    spot_prob: float = 1.0
    spot_distance_m: tuple[float, float] = (0.5, 0.8)


class LightRigSpec(_Model):
    """Randomized light rig (Tasks 11e / 11f, randomize.sample_light_rig): a key light,
    `side_lights` side / fill lights and a bounce fill from the table, compiled into every scene
    (MuJoCo's light count is fixed at compile; unused lights are switched off). Per episode: the
    room regime (bright, or `dark_room`); the key is always on and casts a shadow; each side
    light is on with `side_on_prob` and casts a shadow with `shadow_prob` (at most
    randomize.MAX_SHADOW_LIGHTS casters in all). Each rig light is directional or (with
    `spot_prob`) a spot lamp aimed at the workspace (inverse-square falloff, 1 at the workspace
    centre; never nearer than `lamp_min_dist_m` to the hand's way or that centre), from a random
    azimuth and an elevation in its range, colour temperature in `color_temp_k`, specular in
    `specular`. The diffuse levels are scaled so that the table top receives `table_light` x the
    nominal look light (realism.LOOK_LIGHT) x the episode's `intensity` draw: the looks' tone
    (calibrated under LOOK_LIGHT) keeps the overall exposure. Ranges are [lo, hi], uniform.
    The defaults are the red-cube task's calibrated values (task-11f report)."""
    # the table top's light relative to the look's nominal one (1.08: the real auto-exposure keeps the
    # table centre at ~156-160 grey; the lamps' falloff makes the sim's view darker than the centre)
    table_light: float = 1.08
    # headlight ambient, as a share of the table top's light (< 1: the rest is the lights')
    ambient: tuple[float, float] = (0.3, 0.6)
    key_elevation_deg: tuple[float, float] = (50.0, 88.0)
    side_lights: int = 2
    side_on_prob: float = 0.5
    side_elevation_deg: tuple[float, float] = (10.0, 60.0)
    side_weight: tuple[float, float] = (0.2, 0.8)          # side diffuse / key diffuse
    shadow_prob: float = 0.5
    spot_prob: float = 0.8
    spot_distance_m: tuple[float, float] = (1.0, 2.0)      # from the workspace centre
    lamp_min_dist_m: float = 0.4                           # from the hand's way and the workspace centre
    spot_cutoff_deg: tuple[float, float] = (55.0, 80.0)
    specular: tuple[float, float] = (0.0, 0.3)
    color_temp_k: tuple[float, float] = (4000.0, 6500.0)
    # bounce fill: directional, upwards within bounce_tilt_deg of +z, no shadow; diffuse =
    # strength x the table's mean colour x the table's received light (stand-in for the light
    # the table reflects onto the gripper's down-facing surfaces)
    bounce: tuple[float, float] = (0.3, 0.9)
    bounce_tilt_deg: float = 30.0
    dark_room: DarkRoomSpec = DarkRoomSpec()

    @model_validator(mode="after")
    def _ambient_share(self):
        for a in (self.ambient, self.dark_room.ambient):
            if not 0.0 <= a[0] <= a[1] < 1.0:
                raise ValueError("lighting.rig ambient: a share of the table's light, 0 <= lo <= hi < 1")
        return self


class LightingSpec(_Model):
    intensity: tuple[float, float] = (1.0, 1.0)   # multiplier range (headlight + lights)
    dir_jitter_deg: float = 0.0                   # cone half-angle around straight down
    # Task 11e: the randomized light rig (replaces the scene's lights; intensity = its exposure
    # factor, dir_jitter_deg unused but still drawn, so the random streams stay as they were)
    rig: LightRigSpec | None = None


class TexturesSpec(_Model):
    """none: the scene's own; procedural: a random flat / checker / noise texture per episode;
    from_demos (Task 11a, realism.py): table = the look built from the real demos by `simgen
    realism build` (tablecloth, table extent, room skybox, lighting, object colours, lens
    vignette and tone); floor = hidden (the room panorama shows past the table edge), only
    with the table's from_demos."""
    table: Literal["none", "procedural", "from_demos"] = "none"
    floor: Literal["none", "procedural", "from_demos"] = "none"

    @model_validator(mode="after")
    def _floor_needs_table(self):
        if self.floor == "from_demos" and self.table != "from_demos":
            raise ValueError("textures.floor: from_demos needs textures.table: from_demos")
        return self


class DistractorsSpec(_Model):
    count: tuple[int, int] = (0, 0)                # inclusive range
    shapes: list[Literal["box", "cylinder", "sphere"]] = ["box", "cylinder", "sphere"]
    size: tuple[float, float] = (0.02, 0.08)       # full extent (edge / diameter) range, metres
    avoid: list[str] = []                          # task objects to keep clear of


class LookSourceSpec(_Model):
    """One source of the from_demos look mix (Task 11b): real asset sets (`simgen realism
    build`, drawn by their real episode count) or the CC0 library (texture_library.py)."""
    weight: float = Field(gt=0)
    sets: list[str] = []
    library: bool = False

    @model_validator(mode="after")
    def _one_kind(self):
        if bool(self.sets) == self.library:
            raise ValueError("a look source has either `sets` or `library: true`")
        return self


class RandomizeSpec(_Model):
    """Per-episode visual randomization (all channels default to off)."""
    lighting: LightingSpec = LightingSpec()
    textures: TexturesSpec = TexturesSpec()
    # textures.table: from_demos - per episode a look source drawn by weight (realism.sample_look);
    # None: every real asset set, by its real episode count (Task 11a)
    look_mix: dict[str, LookSourceSpec] | None = None
    distractors: DistractorsSpec = DistractorsSpec()
    camera_jitter_m: float = 0.0
    # wrist-camera rotation noise (deg, per axis, optical frame) added to a measured unit
    # mount drawn per episode (randomize.sample_randomization)
    camera_rot_jitter_deg: float = 0.0

    @model_validator(mode="after")
    def _mix_needs_demo_look(self):
        if self.look_mix is not None and self.textures.table != "from_demos":
            raise ValueError("look_mix needs textures.table: from_demos")
        return self


class EnvironmentSpec(_Model):
    table: TableSpec
    randomize: RandomizeSpec = RandomizeSpec()


# --- solver / success ------------------------------------------------------

# One-key dicts: {name: params}. Params may be a mapping or a bare value
# (e.g. `{released: cube}`).
SkillCall = dict[str, Any]
PredicateCall = dict[str, Any]


class SuccessSpec(_Model):
    all: list[PredicateCall]


def _call_name(call: dict, kind: str) -> str:
    if len(call) != 1:
        raise ValueError(f"each {kind} call must be a one-key dict, got {list(call)}")
    return next(iter(call))


class TaskSpec(_Model):
    name: str
    language: str
    grounding: Path | None = None
    frame: Literal["level_start"]
    objects: dict[str, ObjectSpec]
    placement: dict[str, PlacementSpec]
    environment: EnvironmentSpec
    solver: list[SkillCall]
    success: SuccessSpec
    embodiments: list[Literal["floating", "openarm"]]
    cameras: list[Literal["wrist", "head"]]
    # Task 24: generation keeps only the episodes the OpenArm can reach at some per-episode
    # placement (arm_reach.py); a draw that no placement reaches fails as `unreachable_arm`
    arm_reachable: bool = False
    # Task 25: ... and the placement must also pass the OpenArm collision gate (arm vs arm, vs its
    # base / pedestal, vs the table; openarm_gripette_simu.collision_gate) on every frame; a draw
    # whose reaching placements all collide fails as `arm_collision`. Needs arm_reachable.
    arm_collision_gate: bool = False

    @model_validator(mode="after")
    def _names_registered(self):
        if self.arm_collision_gate and not self.arm_reachable:
            raise ValueError("arm_collision_gate needs arm_reachable (it gates the placement search)")
        for call in self.solver:
            n = _call_name(call, "skill")
            if n not in SKILLS:
                raise ValueError(f"unknown skill '{n}' (registered: {sorted(SKILLS)})")
        for call in self.success.all:
            n = _call_name(call, "predicate")
            if n not in PREDICATES:
                raise ValueError(
                    f"unknown predicate '{n}' (registered: {sorted(PREDICATES)})")
        return self

    def spec_hash(self) -> str:
        """sha256 of the canonical JSON dump, first 12 hex chars."""
        d = self.model_dump(mode="json")
        for o in d["objects"].values():       # an unset `detect` (added later) leaves hashes as they were
            if o.get("detect") is None:
                o.pop("detect", None)
        rnd = d["environment"]["randomize"]                   # same for an unset rotation noise
        if rnd.get("camera_rot_jitter_deg") == 0.0:
            rnd.pop("camera_rot_jitter_deg")
        if rnd.get("look_mix") is None:                        # same for an unset look mix
            rnd.pop("look_mix", None)
        if rnd["lighting"].get("rig") is None:                 # same for an unset light rig
            rnd["lighting"].pop("rig", None)
        if not d.get("arm_reachable"):                         # same without the reach filter
            d.pop("arm_reachable", None)
        if not d.get("arm_collision_gate"):                    # same without the collision gate
            d.pop("arm_collision_gate", None)
        canon = json.dumps(d, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode()).hexdigest()[:12]


def _import_plugins(plugins_py: Path) -> None:
    """Import plugins.py so its @register_* decorators run before validation."""
    mod_name = f"_simgen_plugins_{abs(hash(str(plugins_py.resolve())))}"
    spec = importlib.util.spec_from_file_location(mod_name, plugins_py)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def load_task(path: Path) -> TaskSpec:
    """Load a task from a directory (containing task.yaml) or a task.yaml path."""
    path = Path(path)
    yaml_path = path / "task.yaml" if path.is_dir() else path
    plugins_py = yaml_path.parent / "plugins.py"
    if plugins_py.exists():
        _import_plugins(plugins_py)
    return TaskSpec.model_validate(yaml.safe_load(yaml_path.read_text()))
