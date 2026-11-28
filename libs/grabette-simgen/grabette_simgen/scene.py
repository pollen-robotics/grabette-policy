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


@dataclass
class SceneIndex:
    """Ids per object name. `joint[name]` is None for fixed objects."""
    body: dict[str, int] = field(default_factory=dict)
    geoms: dict[str, list[int]] = field(default_factory=dict)
    joint: dict[str, int | None] = field(default_factory=dict)
    object_specs: dict[str, Any] = field(default_factory=dict)   # name -> ObjectSpec
    spawn_z: dict[str, float] = field(default_factory=dict)      # body z in world at build
    gripper_bodies: list[int] = field(default_factory=list)      # gripper root + descendants
    finger_tip_geoms: tuple[int, int] | None = None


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

    # Table: top face at L z = 0.
    sx, sy = spec.environment.table.size[:2]
    T_table = T_wL @ _translation(TABLE_CENTER_XY[0], TABLE_CENTER_XY[1], -TABLE_THICKNESS / 2)
    table = ms.worldbody.add_body(name="simgen_table", **_place(T_table))
    table.add_geom(name="simgen_tabletop", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[sx / 2, sy / 2, TABLE_THICKNESS / 2], rgba=[0.65, 0.45, 0.25, 1])

    # Objects: body origin at (x, y, 0) in L, yawed about L's z.
    for name, ospec in spec.objects.items():
        x, y, yaw = scene.poses[name]
        c, s = np.cos(yaw), np.sin(yaw)
        T_L_obj = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        body = ms.worldbody.add_body(name=name, **_place(T_wL @ T_L_obj))
        if not ospec.fixed:
            body.add_freejoint(name=f"{name}_joint")
        add_object(body, name, ospec, ms)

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
        index.finger_tip_geoms = (model.geom(tips[0]).id, model.geom(tips[1]).id)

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
