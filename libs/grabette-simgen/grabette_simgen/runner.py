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
from .sampling import SceneSample, sample_scene
from .scene import build_scene
from .skills import Plan, SceneState, SkillStyle, Waypoint, default_style
from .spec import TaskSpec

SETTLE_S = 0.5          # final settle, gripper open, before evaluating success
LIFT_CHECK_H = 0.05     # a picked object that never rose this high -> "not_lifted"
# Gripper vs table: deepest contact (sampled at every recorded frame) above this
# fails the episode with reason "table_penetration".
MAX_TABLE_PENETRATION = 0.001
TABLETOP_GEOM = "simgen_tabletop"   # added by scene.build_scene


def _jsonable(obj) -> dict:
    """Dataclass -> plain JSON-able dict (numpy arrays/scalars become lists/numbers)."""
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))
    return json.loads(json.dumps(dataclasses.asdict(obj), default=default))


def _style(grounding, rng: np.random.Generator) -> SkillStyle:
    if grounding is not None:
        raise NotImplementedError("grounded skill styles (sample_style) come in Task 9")
    return default_style()


def plan_episode(spec: TaskSpec, scene: SceneSample, style: SkillStyle) -> Plan:
    """Chain the spec's solver skills from the start pose, then a SETTLE_S open pause."""
    state = SceneState(poses=dict(scene.poses), objects=dict(spec.objects),
                       T_L=np.asarray(scene.start_T_L, dtype=float), t=0.0)
    wps = [Waypoint(0.0, state.T_L.copy(), "open")]
    for call in spec.solver:
        (name, params), = call.items()
        params = {k: v for k, v in dict(params).items() if k != "style"}
        new = SKILLS[name](state, style=style, **params)
        wps += new
        state.T_L, state.t = new[-1].T_L, new[-1].t
    wps.append(Waypoint(state.t + SETTLE_S, state.T_L.copy(), "open"))
    return Plan(wps)


def run_episode(spec: TaskSpec, emb, seed: int, grounding=None,
                render: bool = True) -> tuple[EpisodeRecord, bool, dict[str, Any]]:
    """One scripted episode, fully determined by (spec, embodiment, seed).

    Returns (record, success, info); info = {"predicates": {name: bool},
    "reason": None | "table_penetration" | "not_lifted:<obj>" | "failed:<pred>+<pred>",
    "max_lift": {picked object: highest rise above its spawn z (m)},
    "max_table_penetration": deepest gripper-tabletop contact over the episode (m, >= 0),
    "scene": JSON-able SceneSample, "randomization": JSON-able RandomizationSample}.
    """
    if "head" in spec.cameras:
        raise NotImplementedError("head camera (Casquette) not implemented in v1")
    rng = np.random.default_rng(seed)
    scene = sample_scene(spec, grounding, rng)
    rand = sample_randomization(spec.environment.randomize, scene, spec, rng)
    style = _style(grounding, rng)

    model, idx = build_scene(spec, emb, scene, rand)
    sim = emb.make_sim(model)
    emb.reset(sim, scene)
    plan = plan_episode(spec, scene, style)

    picked = [p["object"] for call in spec.solver for n, p in call.items() if n == "pick"]
    max_lift = {o: -np.inf for o in picked}
    table = model.geom(TABLETOP_GEOM).id
    gripper = set(idx.gripper_bodies)
    max_pen = 0.0

    def track(k, s):
        nonlocal max_pen
        for o in picked:
            max_lift[o] = max(max_lift[o], float(s.data.xpos[idx.body[o]][2] - idx.spawn_z[o]))
        for c in s.data.contact[:s.data.ncon]:     # gripper geom vs tabletop: dist < 0 = penetration
            g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 == table else g1 if g2 == table else None
            if other is not None and int(s.model.geom_bodyid[other]) in gripper:
                max_pen = max(max_pen, -float(c.dist))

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
                     "scene": _jsonable(scene), "randomization": _jsonable(rand)}
