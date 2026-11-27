"""Build the MuJoCo model of a task: embodiment base scene + table + objects."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import mujoco
import numpy as np
from gripette_sim import simulation as _gsim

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


class _CaptureMuJoCo:
    """Stand-in for the `mujoco` module inside gripette_sim.simulation that
    captures the inlined XML instead of compiling it."""

    def __init__(self, sink: dict):
        class _Model:
            @staticmethod
            def from_xml_path(path):
                sink["dir"] = Path(path).parent
                sink["xml"] = Path(path).read_text()
        self.MjModel = _Model

    def __getattr__(self, name):
        return getattr(mujoco, name)


def _inlined_xml(base_scene: Path) -> tuple[str, Path]:
    """Run gripette_sim's include-inlining on `base_scene` and return the XML
    string (and the directory it was resolved against) instead of a model.

    `_load_model` only returns a compiled MjModel, so its final compile call is
    intercepted: reuse without modifying or copying gripette-sim.
    """
    sink: dict = {}
    with mock.patch.object(_gsim, "mujoco", _CaptureMuJoCo(sink)):
        _gsim._load_model(Path(base_scene).resolve())
    return sink["xml"], sink["dir"]


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).ravel())
    return q


def _place(T: np.ndarray) -> dict[str, Any]:
    return dict(pos=T[:3, 3].tolist(), quat=_mat_to_quat(T[:3, :3]).tolist())


def build_scene(spec: TaskSpec, emb: "Embodiment", scene: "SceneSample",
                rand: Any | None) -> tuple[mujoco.MjModel, SceneIndex]:
    """Compile the scene. `rand` (RandomizationSample) is applied by Task 3+."""
    xml, xml_dir = _inlined_xml(emb.base_scene)
    ms = mujoco.MjSpec.from_string(xml)
    ms.modelfiledir = str(xml_dir)          # relative asset paths resolve as in _load_model

    for name in emb.strip_bodies:
        body = ms.body(name)
        if body is None:
            raise ValueError(f"strip_bodies: no body '{name}' in {emb.base_scene}")
        ms.delete(body)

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

    model = ms.compile()

    index = SceneIndex()
    for name, ospec in spec.objects.items():
        bid = model.body(name).id
        index.body[name] = bid
        index.geoms[name] = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid]
        index.joint[name] = None if ospec.fixed else model.joint(f"{name}_joint").id
    return model, index


def _translation(x, y, z) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T
