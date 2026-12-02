"""Task 25: are the gate's convex hulls too coarse? For gate contacts closer than LIMIT, the
gate's (hull) distance vs the exact distance between the original (non-convex) triangle meshes
(coal BVH, shipped with placo), per link pair. The gate here excludes no pair (exclude=()), so
the excluded pairs show up too.

usage: hull_vs_mesh.py N_CONFIGS [--probe PROBE.json]
  configs: N random arm configurations in the driver IK limits (fixed generator), and with
  --probe, the 10 Hz IK chains of a gate_probe.py output's feasible placements (re-run in the
  search process: chain_at_base) - the configurations the episodes actually use.
"""
import argparse
import collections
import contextlib
import io
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import coal  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

LIMIT = 0.010


def bvh(m, g):
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
    f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]].astype(int)
    b = coal.BVHModelOBBRSS()
    b.beginModel(len(f), len(v))
    b.addVertices(v)
    b.addTriangles(f)
    b.endModel()
    return b


def tf(d, g):
    return coal.Transform3s(d.geom_xmat[g].reshape(3, 3).copy(), d.geom_xpos[g].copy())


def exact(m, d, models, b1, b2):
    """Exact min distance between the meshes of bodies b1, b2 (all their collision geoms, unpruned)."""
    best = np.inf
    req, res = coal.DistanceRequest(), coal.DistanceResult()
    for g1 in (g for g in models if m.geom_bodyid[g] == b1):
        for g2 in (g for g in models if m.geom_bodyid[g] == b2):
            res.clear()
            best = min(best, coal.distance(models[g1], tf(d, g1), models[g2], tf(d, g2), req, res))
    return best


def probe_configs(path):
    from grabette_simgen.arm_reach import SearchProcess, control_trajectory
    from grabette_simgen.embodiments.openarm import control_from_pose_frame
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.runner import plan_episode, sample_episode
    from grabette_simgen.spec import load_task
    from pathlib import Path

    import grabette_simgen
    task = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
    spec = load_task(task)
    gr = load_grounding(task, spec)
    res = json.loads(Path(path).read_text())["results"]
    sp = SearchProcess()
    out = []
    for seed, r in sorted(res.items(), key=lambda kv: int(kv[0])):
        if not r["feasible"]:
            continue
        scene, _, style = sample_episode(spec, gr, int(seed), gr.rig)
        C = control_trajectory(plan_episode(spec, scene, style, gr.rig.scene_xml), gr.rig, control_from_pose_frame(gr.rig))
        ch = sp.chain_at_base(C, np.array(r["T_L_base"]), r["placement"]["table_below_shoulder"])
        out += [(int(seed), q) for q in ch.q]
    sp.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--probe")
    a = ap.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        from grabette_simgen.arm_reach import driver_kinematics_kw
        from openarm_gripette_simu.collision_gate import ArmCollisionGate
        from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
    gate = ArmCollisionGate(detect=LIMIT, prune=False, exclude=())      # no pair excluded: the evidence
    m, d = gate.model, gate.data
    models = {g: bvh(m, g) for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
    lim = {n: (lo, hi) for n, lo, hi in driver_kinematics_kw()["joint_limits"]}
    lo = np.array([lim[n][0] for n in ARM_JOINT_NAMES])
    hi = np.array([lim[n][1] for n in ARM_JOINT_NAMES])
    sets = {"random": [(None, q) for q in np.random.default_rng(0).uniform(lo, hi, size=(a.n, 7))]}
    if a.probe:
        sets["episodes"] = probe_configs(a.probe)
    for name, qs in sets.items():
        per = collections.defaultdict(list)                 # pair -> [(hull, exact)]
        for _, q in qs:
            gs = gate.gaps(q)
            for kind, gp in gs.items():
                if kind == "table" or gp.dist >= LIMIT:
                    continue
                b1, b2 = (m.body(n).id for n in gp.pair)
                per[(kind, gp.pair)].append((gp.dist, exact(m, d, models, b1, b2)))
        print(f"{name}: {len(qs)} configurations; closest pair per kind < {LIMIT * 1000:.0f} mm by the hulls:")
        for (kind, pair), v in sorted(per.items(), key=lambda kv: -len(kv[1])):
            h, e = np.array(v).T * 1000
            print(f"  {kind} {pair[0]} / {pair[1]}: {len(v)} configs; hull p50 {np.median(h):.1f} mm (min {h.min():.1f}); "
                  f"exact mesh p50 {np.median(e):.1f} mm (min {e.min():.1f}); exact < 10 mm: {int(np.sum(e < 10))}, "
                  f"exact < 0: {int(np.sum(e < 0))}")


if __name__ == "__main__":
    main()
