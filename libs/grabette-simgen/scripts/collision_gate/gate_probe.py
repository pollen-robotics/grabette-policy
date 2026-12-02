"""Task 25: the per-episode placement search on the plans of seeds A..B-1 (CPU, no render), with or
without the collision gate, optionally with r_arm_roll (driver joint_2) at its mechanical (URDF)
lower limit instead of the driver's -9 deg (measurement only). Writes per-seed results (the
ArmReach json + wall time) to OUT.json.

usage: gate_probe.py OUT.json A B [--workers 4] [--gate on|off] [--relax-roll] [--seeds-file F]
  --seeds-file: a JSON list of seeds to probe instead of A..B-1.
Each worker queries its own search process (arm_reach.SearchProcess), as generation does.
"""
import argparse
import json
import os
import time

os.environ["MUJOCO_GL"] = "egl"
os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
from multiprocessing import get_context  # noqa: E402

# r_arm_roll's mechanical range (the URDF's, deg); the driver allows (-9, 90)
MECHANICAL_JOINT_2 = (-100.0, 90.0)
_W = {}


def _init(gate: bool, relax: bool) -> None:
    os.nice(10)
    from pathlib import Path

    import grabette_simgen
    from grabette_simgen.arm_reach import SearchProcess
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.spec import load_task
    task = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
    spec = load_task(task)
    _W.update(ctx=(spec, load_grounding(task, spec)), gate=gate,
              sp=SearchProcess({"joint_2": MECHANICAL_JOINT_2} if relax else None))


def job(seed: int):
    from grabette_simgen.arm_reach import control_trajectory, finger_trajectory
    from grabette_simgen.embodiments.openarm import control_from_pose_frame
    from grabette_simgen.runner import plan_episode, sample_episode
    spec, g = _W["ctx"]
    scene, _, style = sample_episode(spec, g, seed, g.rig)
    plan = plan_episode(spec, scene, style, g.rig.scene_xml)
    t = time.perf_counter()
    r = _W["sp"].search(control_trajectory(plan, g.rig, control_from_pose_frame(g.rig)), finger_trajectory(plan),
                        gate=_W["gate"])
    return seed, dict(r.to_json(), time_s=r.time_s, wall_s=time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("a", type=int)
    ap.add_argument("b", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gate", choices=("on", "off"), default="on")
    ap.add_argument("--relax-roll", action="store_true")
    ap.add_argument("--seeds-file")
    a = ap.parse_args()
    seeds = json.load(open(a.seeds_file)) if a.seeds_file else list(range(a.a, a.b))
    res = {}
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.gate == "on", a.relax_roll)) as pool:
        for seed, r in pool.imap(job, seeds):
            res[seed] = r
            f, gp = r["failure"], r.get("gap") or {}
            print(seed, r["feasible"], (f or {}).get("cause"), r["stage"], r["n_chains"], f"{r['time_s']:.2f}s",
                  r["placement"] and list(r["placement"].values()), gp.get("min_mm"), gp.get("kind"),
                  f and f["reason"], flush=True)
            with open(a.out, "w") as fh:
                json.dump({"args": vars(a), "results": res}, fh)


if __name__ == "__main__":
    main()
