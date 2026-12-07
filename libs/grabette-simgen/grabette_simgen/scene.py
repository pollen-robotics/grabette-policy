"""Build the MuJoCo model of a task: embodiment base scene + table + objects."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
from gripette_sim.simulation import inline_scene_xml

from .frames import apply_cam0_mount
from .randomize import apply_to_model, apply_to_spec
from .shapes import add_object
from .spec import TaskSpec

if TYPE_CHECKING:
    from .embodiments.base import Embodiment
    from .sampling import SceneSample

# Table slab: thickness and centre (in L, xy) - the table is `environment.table.size`
# wide, its top face is L's z = 0.
TABLE_THICKNESS = 0.03
TABLE_CENTER_XY = (0.25, 0.0)


def default_table_rect(spec: TaskSpec) -> tuple[float, float, float, float]:
    """(x0, x1, y0, y1) of the table top in L from task.yaml (`environment.table.size`
    centred at TABLE_CENTER_XY): the hand-set table, the fallback of a from_demos look
    (whose table_rect, estimated from the demos, replaces it)."""
    sx, sy = spec.environment.table.size[:2]
    cx, cy = TABLE_CENTER_XY
    return cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2


@dataclass
class SceneIndex:
    """Ids per object name. `joint[name]` is None for fixed objects."""
    body: dict[str, int] = field(default_factory=dict)
    geoms: dict[str, list[int]] = field(default_factory=dict)
    joint: dict[str, int | None] = field(default_factory=dict)
    object_specs: dict[str, Any] = field(default_factory=dict)   # name -> ObjectSpec
    spawn_z: dict[str, float] = field(default_factory=dict)      # body z in world at build
    gripper_bodies: list[int] = field(default_factory=list)      # gripper root + descendants
    # per finger tip (thumb, finger): its collision geoms (one, or a pad's convex hulls)
    finger_tip_geoms: tuple[list[int], list[int]] | None = None


def tip_geoms(model: mujoco.MjModel, name: str) -> list[int]:
    """The collision geoms of one finger tip of `Embodiment.finger_tip_geoms`: the geom
    `name`, or else the geoms `name0`, `name1`, ... (a pad decomposed into convex hulls,
    Task 22). An error if there is none."""
    try:
        return [model.geom(name).id]
    except KeyError:
        pass
    ids = []
    while True:
        try:
            ids.append(model.geom(f"{name}{len(ids)}").id)
        except KeyError:
            break
    if not ids:
        raise ValueError(f"finger tip '{name}': no geom '{name}' nor '{name}0', '{name}1', ...")
    return ids


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).ravel())
    return q


def _place(T: np.ndarray) -> dict[str, Any]:
    return dict(pos=T[:3, 3].tolist(), quat=_mat_to_quat(T[:3, :3]).tolist())


def build_scene(spec: TaskSpec, emb: "Embodiment", scene: "SceneSample",
                rand: Any | None) -> tuple[mujoco.MjModel, SceneIndex]:
    """Compile the scene. `rand` (RandomizationSample, optional) adds textures/distractors/lights/camera jitter."""
    base = Path(emb.base_scene).resolve()
    ms = mujoco.MjSpec.from_string(inline_scene_xml(base))
    ms.modelfiledir = str(base.parent)          # relative asset paths resolve as in _load_model

    for name in emb.strip_bodies:
        body = ms.body(name)
        if body is None:
            raise ValueError(f"strip_bodies: no body '{name}' in {emb.base_scene}")
        ms.delete(body)
    edit_spec = getattr(emb, "edit_spec", None)   # optional embodiment hook
    if edit_spec is not None:
        edit_spec(ms)

    T_wL = np.asarray(emb.T_world_L(scene), dtype=float)

    # Table: top face at L z = 0, task.yaml's size at TABLE_CENTER_XY. A from_demos look's
    # extent (estimated from the demos) is what the camera sees (realism.apply_to_spec: a
    # visual slab + the textured quad, this box made invisible); the colliding box keeps
    # covering task.yaml's table (grown to the look's if larger), so the physics of the
    # episodes is not changed by the visual extent: e.g. a demo hand passing over the real
    # table edge near the cube still rests on the table (Task 11a, pool seed 3 styles 129 /
    # 145 / 163 dipped 1-4 mm below the table plane past the demo edge).
    look = None if rand is None else rand.look
    f = default_table_rect(spec)
    r = f if look is None else look["table_rect"]
    if f[0] <= r[0] and r[1] <= f[1] and f[2] <= r[2] and r[3] <= f[3]:     # task.yaml's table
        (cx, cy), (hx, hy) = TABLE_CENTER_XY, [v / 2 for v in spec.environment.table.size[:2]]
    else:
        x0, x1, y0, y1 = min(f[0], r[0]), max(f[1], r[1]), min(f[2], r[2]), max(f[3], r[3])
        cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    T_table = T_wL @ _translation(cx, cy, -TABLE_THICKNESS / 2)
    table = ms.worldbody.add_body(name="simgen_table", **_place(T_table))
    table.add_geom(name="simgen_tabletop", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[hx, hy, TABLE_THICKNESS / 2], rgba=[0.65, 0.45, 0.25, 1])

    # Objects: body origin at (x, y, 0) in L, yawed about L's z; a look's demo colours.
    for name, ospec in spec.objects.items():
        x, y, yaw = scene.poses[name]
        c, s = np.cos(yaw), np.sin(yaw)
        T_L_obj = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        body = ms.worldbody.add_body(name=name, **_place(T_wL @ T_L_obj))
        if not ospec.fixed:
            body.add_freejoint(name=f"{name}_joint")
        rgba = None if look is None else look["object_rgba"].get(name)
        add_object(body, name, ospec if rgba is None else ospec.model_copy(update={"rgba": rgba}), ms)

    if rand is not None:
        apply_to_spec(ms, rand, T_wL)
    model = ms.compile()
    # a real episode's unit mount (replay) and the generation mount noise are exclusive:
    # composing both would rotate the camera twice
    if scene.cam0_mount_deg is not None and rand is not None and np.any(rand.camera_rot_deg):
        raise ValueError("build_scene: scene.cam0_mount_deg and rand.camera_rot_deg both set")
    if scene.cam0_mount_deg is not None:        # a real episode's unit (replay), applied once
        apply_cam0_mount(model, scene.cam0_mount_deg)
    if rand is not None:
        apply_to_model(model, rand)

    index = SceneIndex()
    for name, ospec in spec.objects.items():
        bid = model.body(name).id
        index.body[name] = bid
        index.geoms[name] = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid]
        index.object_specs[name] = ospec
        index.joint[name] = None if ospec.fixed else model.joint(f"{name}_joint").id

    # Gripper info (optional embodiment attributes).
    root = getattr(emb, "gripper_root_body", None)
    if root is not None:
        root_id = model.body(root).id
        for b in range(model.nbody):
            a = b
            while a > 0 and a != root_id:
                a = int(model.body_parentid[a])
            if a == root_id:
                index.gripper_bodies.append(b)
    tips = getattr(emb, "finger_tip_geoms", None)
    if tips is not None:
        index.finger_tip_geoms = (tip_geoms(model, tips[0]), tip_geoms(model, tips[1]))

    # Spawn heights (body origin z in world) for `lifted`.
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for name, bid in index.body.items():
        index.spawn_z[name] = float(data.xpos[bid][2])
    return model, index


def _translation(x, y, z) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T
