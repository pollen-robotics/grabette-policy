"""Exhaustive scan of the full Task 23 coarse box per episode (Task 24 design study, ~60 s / episode):
reach-shell prefilter survivors, feasibility and min joint margin of every survivor (driver-aware chain,
common.py; run in this process, so the last bits depend on its placo build, see arm_reach.py).
Analysis: explore_box_ana.py OUT.json (best margin near the first feasible candidate vs the global best).

usage: explore_box.py OUT.json SEED [SEED ...]
"""
import contextlib
import io
import json
import os
import sys
import time

os.environ["MUJOCO_GL"] = "egl"
os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
os.environ["OMP_NUM_THREADS"] = "1"
os.nice(10)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import itertools  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from common import base_in_L, retargeter, shoulder_z  # noqa: E402
from trajectories import _setup  # noqa: E402


def plan_traj(spec, g, Xinv, seed):
    from grabette_simgen.frames import pose_from_root
    from grabette_simgen.runner import plan_episode, sample_episode
    scene, _, style = sample_episode(spec, g, seed, g.rig)
    plan = plan_episode(spec, scene, style, g.rig.scene_xml)
    T = np.array([plan.sample(t)[0] for t in np.arange(0.0, plan.duration + 1e-9, 0.1)])
    return pose_from_root(T, *g.rig.pose_correction) @ Xinv


def shell(rt, n=200000, seed=0):
    """(shoulder point in base, wrist point in control frame, min, max distance) by sampling."""
    m = rt.model
    d = mujoco.MjData(m)
    from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
    rng = np.random.default_rng(seed)
    qadr = [m.jnt_qposadr[m.joint(nm).id] for nm in ARM_JOINT_NAMES]
    mimic = m.jnt_qposadr[m.joint("r_wrist_roll_mimic").id]
    site = m.site("oak_l").id
    j1, j7 = m.joint("r_arm_pitch").id, m.joint("r_wrist_pitch").id
    mujoco.mj_kinematics(m, d)
    sh = d.xanchor[j1].copy()
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = d.site_xmat[site].reshape(3, 3), d.site_xpos[site]
    p7 = (np.linalg.inv(T) @ np.r_[d.xanchor[j7], 1.0])[:3]
    ds = []
    for _ in range(n // 100):
        for _ in range(100):
            q = rng.uniform(rt.q_lo, rt.q_hi)
            for a, v in zip(qadr, q):
                d.qpos[a] = v
            d.qpos[mimic] = -q[5]
            mujoco.mj_kinematics(m, d)
            ds.append(np.linalg.norm(d.xanchor[j7] - d.xanchor[j1]))
    sh_chk = d.xanchor[j1]
    assert np.allclose(sh_chk, sh)
    return sh, p7, float(min(ds)), float(max(ds))


def main():
    out, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]
    spec, g, Xinv = _setup()
    with contextlib.redirect_stderr(io.StringIO()):
        rt = retargeter()
    q0 = rt.kin.robot.state.q.copy()
    sz = shoulder_z()
    sh, p7, rmin, rmax = shell(rt)
    print("shell", sh.round(3), p7.round(3), rmin, rmax, flush=True)
    xs, ys, ps = np.arange(-0.15, 0.4001, 0.05), np.arange(-0.60, 0.1001, 0.05), np.arange(-75, 60.1, 15)
    depths = [0.34, 0.38, 0.42, 0.46, 0.50]
    res = {"shell": [sh.tolist(), p7.tolist(), rmin, rmax], "eps": {}}
    for s in seeds:
        C = plan_traj(spec, g, Xinv, s)
        rows = []
        t0 = time.time()
        n_all = n_pass = 0
        for tb, x, y, p in itertools.product(depths, xs, ys, ps):
            n_all += 1
            cand = (tb, float(x), float(y), float(p))
            B = base_in_L(C[0], cand, sz)
            Ts = np.linalg.inv(B) @ C
            w = Ts[:, :3, :3] @ p7 + Ts[:, :3, 3]
            dist = np.linalg.norm(w - sh, axis=1)
            if dist.max() > rmax or dist.min() < rmin:
                continue
            n_pass += 1
            rt.kin.robot.state.q = q0.copy()
            r = rt.chain(Ts, sz - tb, early_stop=True)
            rows.append([*cand, bool(r.ok), r.reason, r.fail_frame, float(r.min_joint_margin), float(dist.max())])
        dt = time.time() - t0
        ok = [r for r in rows if r[4]]
        print(f"seed {s}: {len(C)} frames, box {n_all}, shell pass {n_pass}, feasible {len(ok)}, "
              f"best margin {max([r[7] for r in ok], default=None)}, {dt:.1f} s", flush=True)
        res["eps"][str(s)] = {"n_frames": len(C), "rows": rows, "time": dt}
        with open(out, "w") as f:
            json.dump(res, f)


main()
