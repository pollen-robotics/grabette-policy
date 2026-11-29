"""Episode runner: sample -> build -> reset -> plan -> execute -> settle -> evaluate."""
import dataclasses
import json
from typing import Any

import mujoco
import numpy as np

from .episode import EpisodeRecord
from .predicates import evaluate_success
from .randomize import sample_randomization
from .registry import SKILLS
from .sampling import SceneSample, sample_scene, sample_style
from .scene import build_scene
from .skills import Plan, SceneState, SkillStyle, Waypoint, default_style
from .spec import TaskSpec

SETTLE_S = 0.5          # final settle, gripper open, before evaluating success
LIFT_CHECK_H = 0.05     # a picked object that never rose this high -> "not_lifted"
# Gripper vs table: the lowest vertex of ALL the gripper's mesh geoms (visual,
# non-colliding ones included: they are what the camera shows) more than this
# below the table top fails the episode with reason "table_penetration".
# Sampled at every recorded frame (30 fps), so a dip between frames is missed.
MAX_TABLE_PENETRATION = 0.001
TABLETOP_GEOM = "simgen_tabletop"   # added by scene.build_scene


def _gripper_mesh_verts(model: mujoco.MjModel, bodies) -> list[tuple[int, np.ndarray]]:
    """(geom id, (n,3) vertices in the geom frame) of every mesh geom of `bodies`."""
    bodies = set(bodies)
    out = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in bodies and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            m = model.geom_dataid[g]
            a = model.mesh_vertadr[m]
            out.append((g, np.array(model.mesh_vert[a:a + model.mesh_vertnum[m]], dtype=float)))
    return out


def _lowest_z(data: mujoco.MjData, verts: list[tuple[int, np.ndarray]]) -> float:
    """Lowest world z over the given geoms' vertices (needs current geom_xpos / geom_xmat)."""
    return min(float(data.geom_xpos[g][2] + (V @ data.geom_xmat[g].reshape(3, 3)[2]).min())
               for g, V in verts)


def _jsonable(obj) -> dict:
    """Dataclass -> plain JSON-able dict (numpy arrays/scalars become lists/numbers)."""
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))
    return json.loads(json.dumps(dataclasses.asdict(obj), default=default))


def rig_mounts(rig) -> list:
    """The measured cam0 unit mounts of an embodiment's rig (generation draws from them);
    none without a rig."""
    return [] if rig is None else list(rig.cam0_mount_rotvec_deg.values())


def _style(grounding, rng: np.random.Generator, scene: SceneSample | None = None,
           spec: TaskSpec | None = None) -> SkillStyle:
    """The episode's skill style: drawn from the grounding, paired with the scene (Task
    10f, sampling.sample_style); default_style() without a grounding."""
    return default_style() if grounding is None else sample_style(grounding, rng, scene, spec)


def plan_episode(spec: TaskSpec, scene: SceneSample, style: SkillStyle,
                 scene_xml=None) -> Plan:
    """Chain the spec's solver skills from the start pose, then a SETTLE_S open pause.
    scene_xml: the embodiment's floating scene (gripper geometry; None = default rig)."""
    state = SceneState(poses=dict(scene.poses), objects=dict(spec.objects),
                       T_L=np.asarray(scene.start_T_L, dtype=float), t=0.0, scene_xml=scene_xml)
    wps = [Waypoint(0.0, state.T_L.copy(), "open")]
    for call in spec.solver:
        (name, params), = call.items()
        params = {k: v for k, v in dict(params).items() if k != "style"}
        new = SKILLS[name](state, style=style, **params)
        wps += new
        state.T_L, state.t = new[-1].T_L, new[-1].t
    wps.append(Waypoint(state.t + SETTLE_S, state.T_L.copy(), "open"))
    return Plan(wps)


def run_episode(spec: TaskSpec, emb, seed: int, grounding=None, render: bool = True,
                style: SkillStyle | None = None) -> tuple[EpisodeRecord, bool, dict[str, Any]]:
    """One scripted episode, fully determined by (spec, embodiment, seed).

    `style` (optional) replaces the sampled skill style (used by the style-pool
    sweep to evaluate one real style; the scene is sampled as usual).

    Returns (record, success, info); info = {"predicates": {name: bool},
    "reason": None | "table_penetration" | "not_lifted:<obj>" | "failed:<pred>+<pred>",
    "max_lift": {picked object: highest rise above its spawn z (m)},
    "max_table_penetration": max(0, table top z - lowest gripper mesh vertex z) over
        the recorded frames (30 fps), all mesh geoms incl. visual ones (m),
    "scene": JSON-able SceneSample, "randomization": JSON-able RandomizationSample,
    "style": JSON-able SkillStyle actually used}.
    """
    if "head" in spec.cameras:
        raise NotImplementedError("head camera (Casquette) not implemented in v1")
    rng = np.random.default_rng(seed)
    rig = getattr(emb, "rig", None)
    scene = sample_scene(spec, grounding, rng)
    rand = sample_randomization(spec.environment.randomize, scene, spec, rng, rig_mounts(rig))
    sampled = _style(grounding, rng, scene, spec)    # drawn anyway: same rng stream either way
    style = sampled if style is None else style

    model, idx = build_scene(spec, emb, scene, rand)
    sim = emb.make_sim(model)
    emb.reset(sim, scene)
    plan = plan_episode(spec, scene, style, None if rig is None else rig.scene_xml)

    picked = [p["object"] for call in spec.solver for n, p in call.items() if n == "pick"]
    max_lift = {o: -np.inf for o in picked}
    table = model.geom(TABLETOP_GEOM).id
    verts = _gripper_mesh_verts(model, idx.gripper_bodies)   # cached once, moved per frame
    assert verts or not idx.gripper_bodies, "gripper bodies without mesh geoms: no clearance check"
    max_pen = 0.0

    def track(k, s):
        nonlocal max_pen
        for o in picked:
            max_lift[o] = max(max_lift[o], float(s.data.xpos[idx.body[o]][2] - idx.spawn_z[o]))
        if verts:
            # table top z: the tabletop box is level in the world (L is level)
            top = float(s.data.geom_xpos[table][2] + s.model.geom_size[table][2])
            max_pen = max(max_pen, top - _lowest_z(s.data, verts))

    rec = emb.execute(sim, plan, track, render=render)
    rec.seed = seed
    mujoco.mj_forward(sim.model, sim.data)
    ok, detail = evaluate_success(spec, sim.model, sim.data, idx)

    reason = None
    if max_pen > MAX_TABLE_PENETRATION:
        ok, reason = False, "table_penetration"
    elif not ok:
        dropped = [o for o in picked if max_lift[o] < LIFT_CHECK_H]
        reason = (f"not_lifted:{dropped[0]}" if dropped
                  else "failed:" + "+".join(k for k, v in detail.items() if not v))
    return rec, ok, {"predicates": detail, "reason": reason, "max_lift": max_lift,
                     "max_table_penetration": max_pen,
                     "scene": _jsonable(scene), "randomization": _jsonable(rand),
                     "style": _jsonable(style)}
