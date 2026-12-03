"""Run arm_reach.episode_reach on the plans of seeds A:B (CPU, no render); write per-seed results.

usage: reach_probe.py OUT.json A B [WORKERS]
"""
import json
import os
import sys
import time

os.environ["MUJOCO_GL"] = "egl"
os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from multiprocessing import get_context  # noqa: E402

_W = {}


def job(seed):
    if not _W:
        os.nice(10)
        from grabette_simgen.grounding import load_grounding
        from grabette_simgen.spec import load_task
        import grabette_simgen
        from pathlib import Path
        task = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
        spec = load_task(task)
        _W["ctx"] = (spec, load_grounding(task, spec))
    from grabette_simgen.arm_reach import episode_reach
    from grabette_simgen.runner import plan_episode, sample_episode
    spec, g = _W["ctx"]
    t = time.perf_counter()
    scene, _, style = sample_episode(spec, g, seed, g.rig)
    plan = plan_episode(spec, scene, style, g.rig.scene_xml)
    t_plan = time.perf_counter() - t
    r = episode_reach(plan, g.rig)
    return seed, t_plan, dict(r.to_json(), time_s=r.time_s)


def main():
    out, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    res = {}
    with get_context("spawn").Pool(workers) as pool:
        for seed, t_plan, r in pool.imap(job, range(a, b)):
            res[seed] = {"t_plan": t_plan, **r}
            f = r["failure"]
            print(seed, r["feasible"], r["stage"], r["n_chains"], f"{r['time_s']:.2f}s plan {t_plan:.2f}s",
                  r["placement"], r["min_joint_margin"], f and (f["reason"], f["fail_step"], f["limits_at_fail"]),
                  flush=True)
            with open(out, "w") as fh:
                json.dump(res, fh)


if __name__ == "__main__":
    main()
