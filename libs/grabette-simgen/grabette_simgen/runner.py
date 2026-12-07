"""Episode runner: sample -> build -> reset -> plan -> execute -> settle -> evaluate -> trim rest."""
import dataclasses
import itertools
import json
import queue
import threading
from collections import deque
from typing import Any, Iterable, Iterator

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
# Gripper pushed off its plan (Task 14b): the root's rotation more than this away from the
# plan's at a recorded frame fails the episode with reason "gripper_blocked". Pilot (500 eps,
# task-14b report): plan-vs-recorded rotation error p99 < 12 deg on clean episodes; a gripper
# that hit a distractor on its reach was twisted 107 deg, then snapped back to the plan at up
# to 52 deg per frame (real data: per-frame steps above 8.33 deg are rotation glitches).
MAX_TRACK_ROT_DEG = 30.0
# Rest trimming of the recorded episode (Task 14b), hand at rest = root speed below REST_V
# (m/s, between consecutive frames, as the sim-vs-real comparison measures it): the first
# LEAD_TRIM_S of the leading rest are dropped (pilot start rest p50 0.47 s vs real 0.23 s),
# and the trailing rest is dropped entirely (real episodes end with the hand moving: end rest
# p50 0.0 s, p90 0.07 s; pilot 0.80 s = the retreat's eased stop + the SETTLE_S pause). Only
# the record is trimmed: the plan, its execution and the success check are unchanged.
REST_V = 0.03
LEAD_TRIM_S = 0.25
# Finger-angle sensor noise added to the RECORDED grip channels (Task 11a fix round 1),
# rad, (proximal, distal), white, per frame: the real clean data's frame-to-frame step
# noise (robust MAD sigma per episode, p50 over the 177 red-cube episodes: 0.00227 /
# 0.00090 rad) / sqrt(2). The sim channels were noise-free: graspproj's segmenter then
# estimated a ~5e-8 noise floor and took a finger still creeping by ~1e-6 rad/frame
# under the torque cap for part of the closing ramp, until the release (pilot_v4 eye
# episode 0: "no close found"). Only the record: the simulation is unchanged.
GRIP_NOISE_RAD = (0.0016, 0.00064)
GRIP_NOISE_STREAM = 0x5E4      # the noise generator: default_rng([seed, GRIP_NOISE_STREAM])
# Task 24: the failure reason of a draw no OpenArm placement reaches (spec `arm_reachable`)
UNREACHABLE_ARM = "unreachable_arm"
# Task 25: ... and of a draw every reaching placement of which fails the collision gate (spec
# `arm_collision_gate`); both are rejected and redrawn
ARM_COLLISION = "arm_collision"
ARM_REJECTS = (UNREACHABLE_ARM, ARM_COLLISION)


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


def trim_rest(rec: EpisodeRecord) -> EpisodeRecord:
    """`rec` with its leading rest shortened by LEAD_TRIM_S (at most to 0) and its trailing
    rest removed (see REST_V): frames are kept from the trimmed start to the first frame at
    rest after the last moving step. A record that never moves is returned as is."""
    p = rec.T_L_root[:, :3, 3]
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) * rec.fps     # speed from frame k to k+1
    moving = np.flatnonzero(v >= REST_V)
    if len(moving) == 0:
        return rec
    a = min(int(moving[0]), round(LEAD_TRIM_S * rec.fps))       # leading frames dropped
    b = int(moving[-1]) + 2                                       # end (exclusive)
    return dataclasses.replace(
        rec, T_world_root=rec.T_world_root[a:b], T_L_root=rec.T_L_root[a:b], grip_q=rec.grip_q[a:b],
        images=rec.images[a:b], arm_q=None if rec.arm_q is None else rec.arm_q[a:b])


def add_grip_noise(rec: EpisodeRecord, seed: int) -> EpisodeRecord:
    """`rec` with GRIP_NOISE_RAD white noise on its recorded finger angles, from a generator
    of its own (default_rng([seed, GRIP_NOISE_STREAM])): deterministic per seed, the episode
    rng untouched."""
    rng = np.random.default_rng([int(seed), GRIP_NOISE_STREAM])
    q = np.asarray(rec.grip_q, dtype=float)
    return dataclasses.replace(rec, grip_q=q + rng.normal(0.0, GRIP_NOISE_RAD, q.shape))


def rig_mounts(rig) -> list:
    """The measured cam0 unit mounts of an embodiment's rig (generation draws from them);
    none without a rig."""
    return [] if rig is None else list(rig.cam0_mount_rotvec_deg.values())


def _style(grounding, rng: np.random.Generator, scene: SceneSample | None = None,
           spec: TaskSpec | None = None) -> SkillStyle:
    """The episode's skill style: drawn from the grounding, paired with the scene (Task
    10f, sampling.sample_style); default_style() without a grounding."""
    return default_style() if grounding is None else sample_style(grounding, rng, scene, spec)


def sample_episode(spec: TaskSpec, grounding, seed: int, rig=None):
    """(scene, randomization, sampled style) of `seed`: drawn in this order from ONE parent
    rng seeded by the seed (DECISIONS 8). `generate` (run_episode) and `eval` (simeval) both
    call it, so a seed is the same scene, look, light rig, distractors and camera mount in
    both. The style is drawn even when unused (eval, a style override): same rng stream."""
    rng = np.random.default_rng(seed)
    scene = sample_scene(spec, grounding, rng)
    rand = sample_randomization(spec.environment.randomize, scene, spec, rng, rig_mounts(rig),
                                None if grounding is None else grounding.realism)
    return scene, rand, _style(grounding, rng, scene, spec)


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


_WORKER: dict = {}       # per process: the (task, embodiment) context of `episode_job`


def episode_job(args) -> tuple[int, EpisodeRecord, bool, dict[str, Any]]:
    """(task dir, embodiment name, seed) -> (seed, *run_episode(render=True)): a generate
    worker's job; the spec, grounding and embodiment are loaded once per process, as the CLI
    loads them."""
    from .embodiments import get_embodiment
    from .grounding import load_grounding
    from .spec import load_task
    task, embodiment, seed = args
    key = (str(task), embodiment)
    if _WORKER.get("key") != key:
        spec = load_task(task)
        g = load_grounding(task, spec)
        _WORKER.update(key=key, ctx=(spec, get_embodiment(embodiment, **({} if g is None else {"rig": g.rig})), g))
    spec, emb, g = _WORKER["ctx"]
    return (seed, *run_episode(spec, emb, seed, grounding=g, render=True))


# Longest wait for the producer's running job when `_one_ahead` is closed: a generate episode
# takes ~2-4 s (12 s for the longest seen), so this only bounds a hung job.
JOIN_TIMEOUT_S = 60.0


def _one_ahead(job, args: Iterator) -> Iterator:
    """job(a) for each a of `args`, in order, computed ONE job ahead in a background thread
    (Task 11c): while the consumer works on result k (generate: the dataset writer encoding
    episode k's video), the thread runs job k + 1. At most two results exist at once (the
    consumer's and the one ahead). A job's exception is raised in the consumer. Closing the
    generator (or an exception thrown into it, e.g. the writer failing or Ctrl-C) stops the
    thread: no new job starts, the running one (a job cannot be interrupted: it holds GL
    state) is waited for at most JOIN_TIMEOUT_S, after which the daemon thread is left to
    finish it and exit. The jobs run in that thread (its own GL contexts: an episode's
    renderer is created and used inside its job)."""
    results: queue.Queue = queue.Queue()
    slot, stop = threading.Semaphore(1), threading.Event()

    def produce():
        try:
            for a in args:
                slot.acquire()                 # the previous result was taken
                if stop.is_set():
                    return
                results.put((True, job(a)))
        except BaseException as e:             # noqa: BLE001 - handed to the consumer
            results.put((False, e))
            return
        results.put(None)

    t = threading.Thread(target=produce, daemon=True)
    t.start()
    try:
        while (item := results.get()) is not None:
            ok, value = item
            if not ok:
                raise value
            slot.release()                     # start the next job while this one is consumed
            yield value
    finally:
        stop.set()
        slot.release()                         # a producer waiting for a slot sees `stop`
        t.join(JOIN_TIMEOUT_S)


def run_seeds(job, args: Iterable, workers: int = 1) -> Iterator:
    """job(a) for each a of `args`, yielded IN ORDER. workers > 1: `job` (picklable) runs in a
    spawn pool (pool.single_thread_pool: one thread each, niced, its own EGL context), at
    most workers + 1 jobs ahead of the consumer; the results come back in order, so a
    consumer that stops after some successes sees exactly the serial sequence. Closing the
    generator terminates the pool (the jobs still running are dropped).
    workers = 1: in this process, one job ahead in a background thread (`_one_ahead`)."""
    args = iter(args)
    if workers <= 1:
        yield from _one_ahead(job, args)
        return
    from .pool import single_thread_pool
    with single_thread_pool(workers) as pool:
        pending = deque(pool.apply_async(job, (a,)) for a in itertools.islice(args, workers + 1))
        while pending:
            res = pending.popleft().get()
            nxt = next(args, None)
            if nxt is not None:
                pending.append(pool.apply_async(job, (nxt,)))
            yield res


def run_episode(spec: TaskSpec, emb, seed: int, grounding=None, render: bool = True,
                style: SkillStyle | None = None) -> tuple[EpisodeRecord, bool, dict[str, Any]]:
    """One scripted episode, fully determined by (spec, embodiment, seed).

    `style` (optional) replaces the sampled skill style (used by the style-pool
    sweep to evaluate one real style; the scene is sampled as usual).

    Returns (record, success, info); the record's rest is trimmed (`trim_rest`);
    with spec.arm_reachable (Task 24) the plan is first checked for an OpenArm placement
    (arm_reach.episode_reach; with spec.arm_collision_gate, Task 25, the placement must also
    pass the collision gate): none -> (None, False, info) with reason "unreachable_arm" (no
    placement reaches) or "arm_collision" (every reaching one collides) and nothing simulated;
    else the placement is in rec.meta["arm_placement"];
    info = {"predicates": {name: bool},
    "reason": None | "unreachable_arm" | "arm_collision" | "table_penetration" | "gripper_blocked" |
        "not_lifted:<obj>" | "failed:<pred>+<pred>",
    "max_lift": {picked object: highest rise above its spawn z (m)},
    "max_table_penetration": max(0, table top z - lowest gripper mesh vertex z) over
        the recorded frames (30 fps), all mesh geoms incl. visual ones (m),
    "max_track_rot_deg": largest rotation between the gripper root and the plan over the
        recorded frames (deg; 0 without a named root body), see MAX_TRACK_ROT_DEG,
    "scene": JSON-able SceneSample, "randomization": JSON-able RandomizationSample,
    "style": JSON-able SkillStyle actually used,
    "arm_reach": the placement search (arm_reach.ArmReach.to_json) or None when off}.
    """
    if "head" in spec.cameras:
        raise NotImplementedError("head camera (Casquette) not implemented in v1")
    rig = getattr(emb, "rig", None)
    scene, rand, sampled = sample_episode(spec, grounding, seed, rig)
    style = sampled if style is None else style
    plan = plan_episode(spec, scene, style, None if rig is None else rig.scene_xml)
    reach = None
    if spec.arm_reachable:              # Task 24: before any simulation, the plan alone decides
        from .arm_reach import episode_reach
        from .rig import default_rig
        reach = episode_reach(plan, default_rig() if rig is None else rig, gate=spec.arm_collision_gate)
        if not reach.feasible:
            return None, False, {"predicates": {}, "reason": reach.cause, "max_lift": {},
                                 "max_table_penetration": 0.0, "max_track_rot_deg": 0.0,
                                 "scene": _jsonable(scene), "randomization": _jsonable(rand),
                                 "style": _jsonable(style), "arm_reach": reach.to_json()}

    model, idx = build_scene(spec, emb, scene, rand)
    sim = emb.make_sim(model, look=rand.look)
    emb.reset(sim, scene)

    picked = [p["object"] for call in spec.solver for n, p in call.items() if n == "pick"]
    max_lift = {o: -np.inf for o in picked}
    table = model.geom(TABLETOP_GEOM).id
    verts = _gripper_mesh_verts(model, idx.gripper_bodies)   # cached once, moved per frame
    assert verts or not idx.gripper_bodies, "gripper bodies without mesh geoms: no clearance check"
    max_pen = 0.0
    # gripper root vs the plan (rotation error, deg), when the embodiment names its root body
    root_name = getattr(emb, "gripper_root_body", None)
    root = None if root_name is None else model.body(root_name).id
    T_wL = np.asarray(emb.T_world_L(scene), dtype=float)
    max_track = 0.0

    def track(k, s):
        nonlocal max_pen, max_track
        for o in picked:
            max_lift[o] = max(max_lift[o], float(s.data.xpos[idx.body[o]][2] - idx.spawn_z[o]))
        if verts:
            # table top z: the tabletop box is level in the world (L is level)
            top = float(s.data.geom_xpos[table][2] + s.model.geom_size[table][2])
            max_pen = max(max_pen, top - _lowest_z(s.data, verts))
        if root is not None:
            R_plan = (T_wL @ plan.sample(k / emb.fps)[0])[:3, :3]
            R_act = s.data.xmat[root].reshape(3, 3)
            # angle of R_plan^T R_act from its trace
            c = (np.trace(R_plan.T @ R_act) - 1.0) / 2.0
            max_track = max(max_track, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))))

    rec = emb.execute(sim, plan, track, render=render)
    rec.seed = seed
    mujoco.mj_forward(sim.model, sim.data)
    ok, detail = evaluate_success(spec, sim.model, sim.data, idx)
    rec = trim_rest(rec)                 # the record only; evaluated on the full run above
    rec = add_grip_noise(rec, seed)
    if reach is not None:
        rec.meta["arm_placement"] = reach.to_json()

    reason = None
    if max_pen > MAX_TABLE_PENETRATION:
        ok, reason = False, "table_penetration"
    elif max_track > MAX_TRACK_ROT_DEG:
        ok, reason = False, "gripper_blocked"
    elif not ok:
        dropped = [o for o in picked if max_lift[o] < LIFT_CHECK_H]
        reason = (f"not_lifted:{dropped[0]}" if dropped
                  else "failed:" + "+".join(k for k, v in detail.items() if not v))
    return rec, ok, {"predicates": detail, "reason": reason, "max_lift": max_lift,
                     "max_table_penetration": max_pen, "max_track_rot_deg": max_track,
                     "scene": _jsonable(scene), "randomization": _jsonable(rand),
                     "style": _jsonable(style), "arm_reach": None if reach is None else reach.to_json()}
