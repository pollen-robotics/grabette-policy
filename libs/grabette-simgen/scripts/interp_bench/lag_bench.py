"""Tracking-lag benchmark of the OpenArm control path's joint interpolator (Task 34), no policy, a few minutes.

The sim arm is driven through the eval's real-server path (simeval_openarm.OpenArmEvalEnv: client deltas at the
policy's 30 Hz -> gripette_core ArmServicer IK / integrator -> its interpolator ticking at 50 Hz of sim time ->
driver clips -> MuJoCo position servos), with deterministic Cartesian references:
  * ramps: hold 0.5 s, then the pose frame P moves horizontally towards the robot base axis at 0.1 / 0.3 /
    0.5 m/s for 0.15 m, then holds 1.0 s (overshoot is read on the hold);
  * a 30 mm step, held 1.0 s;
  * demo segments: the v16 eval-seed demos (a --replay dataset) replayed open loop, whole episodes.
Per run and interpolator variant: lag = the time shift of the commanded P path that best matches the achieved
one (5 ms grid), the unshifted tracking error (mean / p95 mm, frames in motion), the overshoot on the hold (mm,
past the end point along the motion), and the RMS jerk of the 50 Hz joint COMMANDS and of the measured joints
(rad/s^3, max over joints).

Variants: exp_a0.3 (grpc_server_real's default), none (exp, alpha 1.0: no filter), ff2 (2nd order + velocity
feedforward, gripette_core.arm_service). Run with the package tree on the path (this worktree's venv).
Usage: python lag_bench.py DATASET [SEEDS (comma)] [N_DEMOS]   e.g. sim_data/ceiling_v16_evalseeds_graspproj
"""
import contextlib
import io
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
import numpy as np  # noqa: E402

from grabette_simgen import simeval, simeval_openarm  # noqa: E402
from grabette_simgen.embodiments import get_embodiment  # noqa: E402
from grabette_simgen.grounding import load_grounding  # noqa: E402
from grabette_simgen.simeval_openarm import OpenArmEvalEnv, recorded_placements  # noqa: E402
from grabette_simgen.spec import load_task  # noqa: E402

DS = Path(sys.argv[1])
SEEDS = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [100000, 100001, 100003]
N_DEMOS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
OUT_JSON = Path(sys.argv[4]) if len(sys.argv) > 4 else None     # also write the tables here
TASK = Path(simeval.__file__).parent / "tasks/red_cube_green_tray/task.yaml"
FPS = simeval.FPS
VARIANTS = (("exp_a0.3", "exp", 0.3), ("none", "exp", 1.0), ("ff2", "ff2", 0.3))
SPEEDS, DIST, STEP = (0.1, 0.3, 0.5), 0.15, 0.03
HOLD0, HOLD1 = 0.5, 1.0

spec = load_task(TASK)
g = load_grounding(TASK, spec)
emb = get_embodiment("openarm", rig=g.rig, placement="per_episode")
contract = simeval.dataset_contract(DS, None)
stored = recorded_placements(DS)
seeds_all, acts_all = simeval.dataset_episodes(DS)
demo_acts = dict(zip(seeds_all, acts_all))


def make_env(mode):
    with contextlib.redirect_stdout(io.StringIO()):
        return OpenArmEvalEnv(spec, emb, g, contract, render=False, start="record", stored_placements=stored,
                              interp_mode=mode)


def run(env, seed, actions_fn):
    """Reset on seed, step the actions; per frame (commanded P, achieved P, measured q), and the 50 Hz commands."""
    env.reset(seed)
    cmds = []
    tick = env._interp_tick

    def rec_tick():
        tick()
        if env.srv._current_cmd_joints is not None:
            cmds.append(env.srv._current_cmd_joints.copy())
    env._interp_tick = rec_tick
    Pc, P, q = [], [], []
    for a in actions_fn(env):
        env.step(np.asarray(a, float))
        Pc.append(simeval.world_from_action(env.T_wP0, env.pose_action(env.cmd_pose))[:3, 3])
        P.append((env._T_world_control() @ env._T_P_rig)[:3, 3])
        q.append(env.sim.get_arm_positions().copy())
    env._interp_tick = tick
    return np.array(Pc), np.array(P), np.array(q), np.array(cmds)


def direction(env):
    """The ramps' unit direction: horizontal, from the start P towards the robot base axis."""
    d = env.placement.T_world_base[:2, 3] - env.T_wP0[:2, 3]
    return np.r_[d / np.linalg.norm(d), 0.0]


def ramp_actions(v, dist):
    def gen(env):
        T0 = env.T_wP0
        d = direction(env)
        n0, n1 = round(HOLD0 * FPS), round(HOLD1 * FPS)
        s = [0.0] * n0
        if v is None:                                   # a step
            s += [dist] * n1
        else:
            k = int(np.ceil(dist / v * FPS))
            s += [min(dist, v * (i + 1) / FPS) for i in range(k)] + [dist] * n1
        for si in s:
            T = T0.copy()
            T[:3, 3] = T0[:3, 3] + si * d
            yield np.r_[simeval.action_from_world(T0, T), 0.0, 0.0]
    return gen


def metrics(Pc, P, q, cmds, d=None, moving=None):
    t = np.arange(len(P)) / FPS
    err = np.linalg.norm(P - Pc, axis=1)
    if moving is None:
        moving = np.r_[False, np.linalg.norm(np.diff(Pc, axis=0), axis=1) > 1e-5]
    # best shift tau: P(t) ~ Pc(t - tau), Pc linearly interpolated
    best, lag = np.inf, 0.0
    for tau in np.arange(-0.1, 0.4001, 0.005):
        tt = t - tau
        ok = moving & (tt >= 0)
        if ok.sum() < 5:
            continue
        Ps = np.stack([np.interp(tt[ok], t, Pc[:, j]) for j in range(3)], axis=1)
        e = np.linalg.norm(P[ok] - Ps, axis=1).mean()
        if e < best:
            best, lag = e, tau
    out = {"lag_ms": 1e3 * lag, "err_mean_mm": 1e3 * err[moving].mean(), "err_p95_mm": 1e3 * np.percentile(err[moving], 95),
           "resid_mm": 1e3 * best}
    if d is not None:
        end = Pc[-1]
        hold = ~moving & (np.arange(len(P)) > np.flatnonzero(moving).max())
        out["overshoot_mm"] = 1e3 * max(0.0, float(((P[hold] - end) @ d).max())) if hold.any() else 0.0
    jc = np.diff(cmds, 3, axis=0) * simeval_openarm.INTERP_HZ ** 3 if len(cmds) > 4 else np.zeros((1, 7))
    jm = np.diff(q, 3, axis=0) * FPS ** 3
    out["jerk_cmd"] = float(np.sqrt((jc ** 2).mean(axis=0)).max())
    out["jerk_meas"] = float(np.sqrt((jm ** 2).mean(axis=0)).max())
    return out


t_start = time.time()
rows = []
for name, mode, alpha in VARIANTS:
    simeval_openarm.INTERP_ALPHA = alpha
    env = make_env(mode)
    for seed in SEEDS:
        for v in (*SPEEDS, None):
            gen = ramp_actions(v, STEP if v is None else DIST)
            Pc, P, q, cmds = run(env, seed, gen)
            m = metrics(Pc, P, q, cmds, d=direction(env))
            rows.append((name, "step 30mm" if v is None else f"ramp {v:.1f} m/s", seed, m))
    for seed in [s for s in SEEDS if s in demo_acts][:N_DEMOS]:
        acts = demo_acts[seed]
        Pc, P, q, cmds = run(env, seed, lambda env, acts=acts: iter(acts))
        rows.append((name, "demo replay", seed, metrics(Pc, P, q, cmds)))
    env.close()

keys = ("lag_ms", "err_mean_mm", "err_p95_mm", "overshoot_mm", "jerk_cmd", "jerk_meas")
print(f"{'variant':9s} {'reference':15s} " + " ".join(f"{k:>12s}" for k in keys) + "   (mean over seeds)")
table = []
for name, _, _ in VARIANTS:
    for ref in (*(f"ramp {v:.1f} m/s" for v in SPEEDS), "step 30mm", "demo replay"):
        ms = [m for n, r, _, m in rows if n == name and r == ref]
        if not ms:
            continue
        mean = {k: float(np.mean([m[k] for m in ms if k in m])) for k in keys if any(k in m for m in ms)}
        table.append({"variant": name, "reference": ref, **mean})
        print(f"{name:9s} {ref:15s} " + " ".join(f"{mean.get(k, float('nan')):12.1f}" for k in keys))
wall = time.time() - t_start
print(f"wall {wall:.0f} s, seeds {SEEDS}")
if OUT_JSON is not None:                                 # the tables, traceable (review M8)
    import json
    OUT_JSON.write_text(json.dumps({"dataset": str(DS), "seeds": SEEDS, "wall_s": round(wall, 1),
                                    "mean_over_seeds": table,
                                    "per_run": [{"variant": n, "reference": r, "seed": s, **m}
                                                for n, r, s, m in rows]}, indent=1))
    print("wrote", OUT_JSON)
