"""Per-episode OpenArm placement: is a planned episode reachable by the arm, and where (Task 24).

User ruling 2026-12-02: every generated episode must be reachable by the OpenArm (with its
DRIVER limits) at SOME placement chosen per episode, as the earlier joint-space sim training
chose one per episode (openarm_gripette_simu: retarget.Placement / world_poses /
Retargeter.chain feasibility, examples/convert_to_jointspace.py). The policy then only sees
episodes the arm can do; the OpenArm eval places the arm per episode the same way
(`simgen eval --embodiment openarm --placement per_episode`).

What is checked (reused by import, unchanged): `Retargeter.chain` along the episode's control
frame (P, the data pose frame) trajectory, 10 Hz from the plan start, on the driver-aware IK of Task 23
(kinematics.driver_ik_limits: RIGHT_DEFAULT_JOINTS_LIMITS shrunk by 3 deg, r_arm_roll >= -6 deg,
wrist roll within ROLL_IK_LIMIT 37 deg; the real server's IK weights 100 / 10): pose within
10 mm / 5 deg at every step, joint step <= 0.30 rad per 0.1 s, pedestal clearance >= 20 mm,
upper arm / forearm / wrist >= 20 mm above the table.

Where: a placement is retarget.Placement's (x, y, psi) of the episode's frame-0 control frame
in the robot base frame plus the table depth below the shoulder pitch axis, searched in Task
23's full box (scripts/placement_search/search.py COARSE and --depths): depth 0.34-0.50 m,
x -0.15..0.40 m, y -0.60..0.10 m, psi -75..60 deg.

Search (no random draw; every chain starts from the same solver state; run in a dedicated
process, see "the search process" below, so the result is a function of the trajectory alone,
whatever the caller searched before; `ReachSearch.search`):
1. warm start: Task 23's nominal "t23"; else
2. sweep: the box's coarse grid (0.04 m, 0.05 m, 0.05 m, 15 deg), candidates whose wrist
   centre would leave the arm's reach shell skipped (`_shell`), in order of distance from t23,
   until the first feasible one (early exit); none -> unreachable;
3. climb: from it, axis-neighbour hill climb on the min joint margin (rad to the nearest IK
   limit over the episode), at the coarse steps, then half, then quarter of them (inside the
   box), stopping once the margin reaches MARGIN_GOOD.
A feasible episode costs ~0.05-3 s (1-70 chains); proving that none of the ~2000-3000 shell
candidates works costs ~45-70 s (Task 24 report).

Collision gate (Task 25, `search(..., gate=True)`, spec `arm_collision_gate`): a candidate is
feasible only if, in addition, every frame of its IK chain passes
openarm_gripette_simu.collision_gate.ArmCollisionGate (arm vs arm, arm vs the robot base /
pedestal, arm links vs the table plane at the candidate's depth; GATE_MARGIN), checked at the
episode's 30 fps: the 10 Hz IK joints and GATE_SUBSTEPS - 1 linear joint interpolations between
consecutive ones, with the plan's finger angles (Plan.track_q_real). The sweep then runs on past
chain-feasible but colliding candidates, the climb only moves to gated ones. No placement passes
the chain -> failure cause "unreachable_arm"; some pass the chain but none the gate -> cause
"arm_collision". Every feasible outcome also carries `gap`: the closest pair over the episode at
the chosen placement (measured up to GAP_CAP), whether the gate was on or not.
"""
import contextlib
import functools
import io
import itertools
import time
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from openarm_gripette_model import names

from .embodiments.openarm_placements import PLACEMENTS
from .frames import pose_from_root

ARM_PITCH = names.arm_joints("r")[0]      # the shoulder pitch joint (its anchor: the table height)

# Task 23's box: (start, stop, step) of the table depth below the shoulder pitch axis (m), the
# anchor x, y (m) and heading psi (deg) in the robot base frame.
BOX = ((0.34, 0.50, 0.04), (-0.15, 0.40, 0.05), (-0.60, 0.10, 0.05), (-75.0, 60.0, 15.0))
WARM_START = tuple(float(v) for v in PLACEMENTS["t23"])
# Driver-aware feasibility, as Task 23 (scripts/placement_search/common.py)
DRIVER_MARGIN_DEG = 3.0
IK_POSITION_WEIGHT, IK_ORIENTATION_WEIGHT = 100.0, 10.0
STEP_S = 0.1             # trajectory sampling (10 Hz)
QSTEP_MAX = 0.30         # rad per step (3 rad/s; the driver allows 8 deg / 20 ms = 7 rad/s)
N_ITER = 20              # IK iterations per warm-started step
# Margin preference: the hill climb stops once the min joint margin reaches this (rad), the
# converter's default --margin_target.
MARGIN_GOOD = 0.1
MARGIN_EPS = 1e-6        # a climb step must improve the margin by more than this
CLIMB_DIVISORS = (1, 2, 4)  # climb steps = the coarse steps / these
# Reach shell of the wrist centre (the wrist pitch axis anchor, rigid on the gripper) around
# the shoulder pitch anchor: sampled once (SHELL_SAMPLES configurations in the IK limits,
# fixed generator), padded by SHELL_PAD so the prefilter never drops a reachable candidate.
SHELL_SAMPLES, SHELL_SEED, SHELL_PAD = 20000, 0, 0.02
LIMIT_EPS = 1e-3         # rad: a joint this close to its IK limit is "at the limit"
# Collision gate (Task 25): checks per 10 Hz IK step (3 = the episode's 30 fps), and the
# distance up to which the closest pair of the chosen placement is measured (m)
GATE_SUBSTEPS = 3
GAP_CAP = 0.02
UNREACHABLE_CAUSE, COLLISION_CAUSE = "unreachable_arm", "arm_collision"


def _quiet():
    """Placo prints the model's neutral-pose self collisions on load."""
    return contextlib.redirect_stdout(io.StringIO())


def _axis(start: float, stop: float, step: float) -> np.ndarray:
    return np.round(np.arange(start, stop + step / 2, step), 6)


@dataclass
class ArmReach:
    """Outcome of the placement search of one episode.

    feasible: some placement in the box makes the whole episode feasible. placement: (table
    depth below the shoulder m, x m, y m, psi deg) of the episode's frame-0 control frame in
    the robot base frame (retarget.Placement's parameters); T_L_base: the robot base in the
    episode's L frame (what the eval needs: it does not depend on which start pose anchors the
    episode); min_joint_margin (rad); stage: "warm" | "sweep" | "climb" | "none"; n_chains,
    time_s: the search's cost; failure (infeasible only): the candidate that got furthest
    along the episode, its reason, step, and the joints at an IK limit there; with the gate, its
    "cause" (UNREACHABLE_CAUSE | COLLISION_CAUSE). gate: the collision gate was applied. gap
    (feasible only): the closest gate pair over the episode at the placement (`_gap`)."""
    feasible: bool
    placement: tuple | None
    T_L_base: np.ndarray | None
    min_joint_margin: float | None
    stage: str
    n_chains: int
    time_s: float
    failure: dict | None = None
    gate: bool = False
    gap: dict | None = None

    @property
    def cause(self) -> str | None:
        """Why infeasible: UNREACHABLE_CAUSE or COLLISION_CAUSE (None when feasible)."""
        if self.feasible:
            return None
        return (self.failure or {}).get("cause", UNREACHABLE_CAUSE)

    def to_json(self) -> dict:
        b = None
        if self.T_L_base is not None:
            T = self.T_L_base
            b = {"x": float(T[0, 3]), "y": float(T[1, 3]), "z": float(T[2, 3]),
                 "yaw_deg": float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))}
        p = None if self.placement is None else dict(zip(("table_below_shoulder", "x", "y", "psi_deg"),
                                                         (float(v) for v in self.placement)))
        return {"feasible": self.feasible, "placement": p, "base_in_L": b,
                "T_L_base": None if self.T_L_base is None else self.T_L_base.tolist(),
                "min_joint_margin": self.min_joint_margin, "stage": self.stage, "n_chains": self.n_chains,
                "failure": self.failure,             # no wall time: the metadata stays reproducible
                **({"gate": True} if self.gate else {}), **({"gap": self.gap} if self.gap is not None else {})}

    @classmethod
    def from_json(cls, d: dict) -> "ArmReach":
        """The inverse of to_json (e.g. a generated episode's meta/simgen.json "arm_placement")."""
        p = d["placement"]
        return cls(d["feasible"], None if p is None else tuple(p[k] for k in ("table_below_shoulder", "x", "y", "psi_deg")),
                   None if d["T_L_base"] is None else np.array(d["T_L_base"], dtype=float), d["min_joint_margin"],
                   d["stage"], d["n_chains"], float(d.get("time_s", 0.0)), d.get("failure"),
                   bool(d.get("gate", False)), d.get("gap"))


def driver_kinematics_kw(overrides_deg: dict | None = None) -> dict:
    """Kinematics kwargs of the driver-aware IK (as scripts/placement_search/common.kin_kw).
    overrides_deg: {driver joint name: (lo, hi) deg} replacing RIGHT_DEFAULT_JOINTS_LIMITS
    entries (measurements only, e.g. joint_2 at its mechanical range; default none)."""
    from openarm_gripette.config_openarm7_follower import RIGHT_DEFAULT_JOINTS_LIMITS
    from openarm_gripette_simu.kinematics import driver_ik_limits
    LIM = {**RIGHT_DEFAULT_JOINTS_LIMITS, **(overrides_deg or {})}
    drv = [LIM[f"joint_{i}"] for i in range(1, 8)]          # ArmSpec order = joint_1..joint_7
    return {"joint_limits": driver_ik_limits(drv, margin_deg=DRIVER_MARGIN_DEG),
            "position_weight": IK_POSITION_WEIGHT, "orientation_weight": IK_ORIENTATION_WEIGHT}


def control_trajectory(plan, rig, step_s: float = STEP_S) -> np.ndarray:
    """(N,4,4) the arm control frame P in L along `plan`, every step_s from t = 0 (the scene's
    start pose) to its end: plan root -> the rig's pose frame -> P (rig.P_in_pose_frame, the
    one per-rig constant; unknown rigs refused). The kinematics serves P on CONTROL_FRAME."""
    from .rig import P_in_pose_frame
    T = np.array([plan.sample(t)[0] for t in np.arange(0.0, plan.duration + 1e-9, step_s)])
    return pose_from_root(T, *rig.pose_correction) @ P_in_pose_frame(rig)


def finger_trajectory(plan, step_s: float = STEP_S) -> np.ndarray:
    """(N,2) the plan's real finger angles (proximal, distal; Plan.track_q_real) at the times
    of control_trajectory."""
    return np.array([plan.track_q_real(t) for t in np.arange(0.0, plan.duration + 1e-9, step_s)])


class ReachSearch:
    """The driver-aware Retargeter and the per-episode placement search (module doc).
    driver_overrides_deg: see driver_kinematics_kw (measurements only)."""

    def __init__(self, driver_overrides_deg: dict | None = None):
        from openarm_gripette_simu.kinematics import Kinematics
        from openarm_gripette_simu.retarget import Limits, Retargeter, load_retarget_model
        with _quiet():
            kin = Kinematics(**driver_kinematics_kw(driver_overrides_deg))
            self.rt = Retargeter(kin, load_retarget_model(), replace(Limits(), qstep_max=QSTEP_MAX), n_iter=N_ITER)
        # placo keeps solver state between IK calls, so the same chain run twice can end on another
        # IK branch; every chain starts from this state (deterministic search)
        self._q_init = kin.robot.state.q.copy()
        self._qd_init = kin.robot.state.qd.copy()
        m = self.rt.model
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        self.shoulder = d.xanchor[m.joint(ARM_PITCH).id].copy()          # base frame
        self.shoulder_z = float(self.shoulder[2])
        self._shell()
        self.grid = [tuple(float(v) for v in c) for c in itertools.product(*(_axis(*a) for a in BOX))]
        self._lo = np.array([a[0] for a in BOX])
        self._hi = np.array([a[1] for a in BOX])
        self._scale = np.array([a[2] for a in BOX])
        # built after the placo Kinematics (whose IK answers are fixed by the process state when
        # it is built, see "the search process"): the solver is built exactly as in Task 24
        from openarm_gripette_simu.collision_gate import ArmCollisionGate
        self.gate = ArmCollisionGate()                     # the decision (GATE_MARGIN)
        self.gauge = ArmCollisionGate(detect=GAP_CAP)        # the gap measurement

    # --- collision gate (Task 25) -----------------------------------------------
    @staticmethod
    def _gate_frames(q: np.ndarray, F: np.ndarray | None):
        """(joints, fingers) at the episode's 30 fps: the 10 Hz IK joints q (N,7) and
        GATE_SUBSTEPS - 1 linear interpolations between consecutive ones; F (N,2) likewise
        (None = open)."""
        F = np.zeros((len(q), 2)) if F is None else np.asarray(F, dtype=float)[:len(q)]
        for i in range(len(q)):
            for k in range(GATE_SUBSTEPS if i + 1 < len(q) else 1):
                s = k / GATE_SUBSTEPS
                j = min(i + 1, len(q) - 1)
                yield i, (1 - s) * q[i] + s * q[j], (1 - s) * F[i] + s * F[j]

    def gate_check(self, q: np.ndarray, F, table_below_shoulder: float) -> dict | None:
        """None if every frame of the chain q passes the gate, else the first violation."""
        self.gate.table_z = self.shoulder_z - table_below_shoulder
        for i, qi, fi in self._gate_frames(q, F):
            reason = self.gate.check(qi, fi)
            if reason is not None:
                return {"step": i, "reason": reason}
        return None

    def _gap(self, q: np.ndarray, F, table_below_shoulder: float) -> dict:
        """The closest gate pair over the chain q (mm, capped at GAP_CAP), overall and by kind."""
        self.gauge.table_z = self.shoulder_z - table_below_shoulder
        from openarm_gripette_simu.collision_gate import Gap
        best, kinds = (0, Gap(GAP_CAP, None, None)), {}
        for i, qi, fi in self._gate_frames(q, F):
            for k, g in self.gauge.gaps(qi, fi).items():
                kinds[k] = min(kinds.get(k, np.inf), g.dist)
                if g.dist < best[1].dist:
                    best = (i, g)
        i, g = best
        return {"min_mm": round(1e3 * g.dist, 4), "kind": g.kind, "pair": None if g.pair is None else list(g.pair),
                "step": i, "cap_mm": 1e3 * GAP_CAP, "by_kind_mm": {k: round(1e3 * v, 4) for k, v in sorted(kinds.items())}}

    def _shell(self) -> None:
        """Wrist centre (r_wrist_pitch anchor) in the control frame, and its distance range from
        the shoulder pitch anchor over sampled joint configurations in the IK limits."""
        from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
        from .embodiments.openarm import control_in_world
        m, rt = self.rt.model, self.rt
        d = mujoco.MjData(m)
        qadr = [m.jnt_qposadr[m.joint(n).id] for n in ARM_JOINT_NAMES]
        j1, j7 = m.joint(ARM_PITCH).id, m.joint(ARM_JOINT_NAMES[-1]).id     # shoulder, wrist pitch
        rng = np.random.default_rng(SHELL_SEED)
        dist = np.empty(SHELL_SAMPLES)
        for k, q in enumerate(rng.uniform(rt.q_lo, rt.q_hi, size=(SHELL_SAMPLES, 7))):
            d.qpos[qadr] = q
            mujoco.mj_kinematics(m, d)
            dist[k] = np.linalg.norm(d.xanchor[j7] - d.xanchor[j1])
            if k == 0:
                T_wC = control_in_world(m, d)
                self.wrist_in_C = T_wC[:3, :3].T @ (d.xanchor[j7] - T_wC[:3, 3])
        self.shell = (float(dist.min()) - SHELL_PAD, float(dist.max()) + SHELL_PAD)

    # --- geometry ---------------------------------------------------------------
    def base_in_L(self, C0: np.ndarray, cand) -> np.ndarray:
        """(4,4) robot base in L for an episode whose frame-0 control frame is C0 (in L) and a
        candidate (table depth below the shoulder, x, y, psi_deg): retarget.world_poses of the placement
        anchor C0 . openarm_placements.anchor_in_control (the pre-#42 CAD oak_l; S1 keeps placements)."""
        from openarm_gripette_simu.retarget import Placement, world_poses
        from .embodiments.openarm_placements import anchor_in_control
        tb, x, y, psi = cand
        A0 = C0 @ anchor_in_control()                          # the placement anchor (CAD oak_l)
        n = A0[:3, :3].T @ np.array([0.0, 0.0, 1.0])          # table normal in the anchor frame
        T_B_A0 = world_poses(np.zeros((1, 3)), np.eye(3)[None], n, float(A0[2, 3]),
                             Placement(self.shoulder_z - tb, x, y, psi))[0]
        return A0 @ np.linalg.inv(T_B_A0)

    def _in_shell(self, W_L: np.ndarray, B: np.ndarray) -> bool:
        """The episode's wrist centres W_L (N,3, in L) all within the shell around the shoulder."""
        s = B[:3, :3] @ self.shoulder + B[:3, 3]
        r = np.linalg.norm(W_L - s, axis=1)
        return bool(r.min() >= self.shell[0] and r.max() <= self.shell[1])

    def chain(self, C: np.ndarray, cand):
        """retarget.Retargeter.chain of the trajectory C (N,4,4 in L) at a candidate."""
        return self.chain_at_base(C, self.base_in_L(C[0], cand), cand[0])

    def chain_at_base(self, C: np.ndarray, T_L_base: np.ndarray, table_below_shoulder: float):
        """retarget.Retargeter.chain of C (N,4,4 in L) with the robot base at T_L_base, from a
        fixed solver state."""
        rob = self.rt.kin.robot
        rob.state.q, rob.state.qd = self._q_init.copy(), self._qd_init.copy()
        with _quiet():
            return self.rt.chain(np.linalg.inv(T_L_base) @ C, self.shoulder_z - table_below_shoulder,
                                 early_stop=True)

    def _limits_hit(self, q: np.ndarray) -> list[str]:
        from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
        lo, hi = q - self.rt.q_lo < LIMIT_EPS, self.rt.q_hi - q < LIMIT_EPS
        return [f"{n}:{'lo' if a else 'hi'}" for n, a, b in zip(ARM_JOINT_NAMES, lo, hi) if a or b]

    # --- search -----------------------------------------------------------------
    def search(self, C: np.ndarray, F: np.ndarray | None = None, gate: bool = False) -> ArmReach:
        """The placement of the episode whose control frame trajectory (in L) is C (module doc);
        F (N,2): its finger angles (finger_trajectory; None = open); gate: apply the collision
        gate (a candidate must also pass it)."""
        t0 = time.perf_counter()
        seen: dict = {}                  # candidate -> its chain (ChainResult)
        gated: dict = {}                 # chain-feasible candidate -> None (passes) | first violation

        def ev(c):
            c = tuple(round(float(v), 6) for v in c)
            if c not in seen:
                seen[c] = self.chain(C, c)
            return c, seen[c]

        def passes(c) -> bool:
            """Chain-feasible and (gate on) collision-free; the gate runs once per candidate,
            only when asked (it costs ~0.5 ms a frame)."""
            if not seen[c].ok:
                return False
            if not gate:
                return True
            if c not in gated:
                gated[c] = self.gate_check(seen[c].q, F, c[0])
            return gated[c] is None

        found = None
        c, r = ev(WARM_START)
        stage = "warm"
        if passes(c):
            found = c
        else:
            stage = "sweep"
            W_L = C[:, :3, :3] @ self.wrist_in_C + C[:, :3, 3]
            ref = np.array(WARM_START)
            order = sorted(self.grid, key=lambda g: (float(np.sum(np.abs(np.array(g) - ref) / self._scale)), g))
            for g in order:
                if not self._in_shell(W_L, self.base_in_L(C[0], g)):
                    continue
                c, r = ev(g)
                if passes(c):
                    found = c
                    break
        if found is None:
            return self._infeasible(C, seen, gated, t0, gate)
        cur, rc = found, seen[found]
        for div in CLIMB_DIVISORS:
            step = self._scale / div
            while rc.min_joint_margin < MARGIN_GOOD:
                # the chain-feasible neighbours, in neighbour order; the best = Task 24's scan
                # (a neighbour replaces the best so far if its margin is larger by MARGIN_EPS);
                # with the gate, a best that fails it is dropped and the scan redone
                nbs = []
                for i, sgn in itertools.product(range(4), (-1.0, 1.0)):
                    nb = np.array(cur)
                    nb[i] += sgn * step[i]
                    if np.any(nb < self._lo - 1e-9) or np.any(nb > self._hi + 1e-9):
                        continue
                    k, rk = ev(nb)
                    if rk.ok:
                        nbs.append(k)
                while True:
                    best = None
                    for k in nbs:
                        if seen[k].min_joint_margin > (rc if best is None else seen[best]).min_joint_margin + MARGIN_EPS:
                            best = k
                    if best is None or passes(best):
                        break
                    nbs.remove(best)
                if best is None:
                    break
                cur, rc, stage = best, seen[best], "climb"
        return ArmReach(True, cur, self.base_in_L(C[0], cur), float(rc.min_joint_margin), stage, len(seen),
                        time.perf_counter() - t0, gate=gate, gap=self._gap(rc.q, F, cur[0]))

    def _infeasible(self, C, seen: dict, gated: dict, t0: float, gate: bool) -> ArmReach:
        """No placement. Unreachable (no candidate passes the chain): the failure of the
        candidate that got furthest along the episode. Colliding (some pass the chain, none the
        gate): the first of them (search order), its violation, and the count by kind."""
        colliding = [c for c, v in gated.items() if v is not None]
        if colliding:
            c = colliding[0]
            kinds: dict = {}
            for v in gated.values():
                k = v["reason"].split()[0]
                kinds[k] = kinds.get(k, 0) + 1
            failure = {"cause": COLLISION_CAUSE, "placement": list(c), "reason": gated[c]["reason"],
                       "fail_step": int(gated[c]["step"]), "n_steps": len(C), "limits_at_fail": [],
                       "n_chain_feasible": len(colliding), "collision_kinds": dict(sorted(kinds.items()))}
        else:
            c, r = max(seen.items(), key=lambda kv: (kv[1].fail_frame, kv[0]))
            failure = {"placement": list(c), "reason": r.reason, "fail_step": int(r.fail_frame), "n_steps": len(C),
                       "limits_at_fail": self._limits_hit(r.q[-1])}
            if gate:
                failure = {"cause": UNREACHABLE_CAUSE, **failure}
        return ArmReach(False, None, None, None, "none", len(seen), time.perf_counter() - t0, failure, gate=gate)


# --- the search process -------------------------------------------------------------------
# Why a process of its own (Task 24 review C1): a placo Kinematics answers every IK query the same
# way for its whole life (any order, any history), but two Kinematics built in the same or in
# different processes can answer bit-differently: 30 built in one process gave 5 different sets
# of solutions to the same 15 IK queries. Which one an object gets is fixed when it is BUILT and
# depends on the process's state at that moment (heap layout: consistent with placo keeping its
# tasks in containers ordered by memory address, so the soft tasks are summed into the QP in
# another order). The search amplifies those last bits (IK branches, the margin thresholds) into
# other placements and feasibility decisions. So the one ReachSearch is built in a dedicated
# process, first thing after its imports and with PYTHONHASHSEED=0: every caller (any generate
# worker, any seed order, any run) queries an identically built solver, and the search is a
# function of the trajectory alone.
# Task 29: that mitigation was not enough (another install path, i.e. another heap layout, still
# moved the answers). The cause is confirmed: placo sums its tasks in heap-address order, and
# gripette_core.Kinematics now rebuilds its solver until the order is canonical, so a Kinematics
# answers the same in any process. The dedicated process is kept (one solver, no rebuild cost
# per caller).

class SearchProcess:
    """Client of the search process (`python -m grabette_simgen.arm_reach RFD WFD`): `search` and
    `chain_at_base` as ReachSearch's, run there; `info`: shoulder_z, box bounds.
    driver_overrides_deg: ReachSearch's (measurements only; default: the driver limits)."""

    def __init__(self, driver_overrides_deg: dict | None = None):
        import json
        import os
        import subprocess
        import sys
        from multiprocessing.connection import Connection

        from .pool import THREAD_VARS
        r1, w1 = os.pipe()                       # requests
        r2, w2 = os.pipe()                       # replies
        # one thread per BLAS / OpenMP pool whoever starts it (a pool worker or a main process)
        env = dict(os.environ, PYTHONHASHSEED="0", **{k: "1" for k in THREAD_VARS})
        self.proc = subprocess.Popen([sys.executable, "-m", "grabette_simgen.arm_reach", str(r1), str(w2),
                                      json.dumps(driver_overrides_deg or {})],
                                     pass_fds=(r1, w2), env=env, stdout=subprocess.DEVNULL)
        os.close(r1)
        os.close(w2)
        self._tx, self._rx = Connection(w1, readable=False), Connection(r2, writable=False)
        self.info = self._call("info")

    def _call(self, name, *args):
        try:
            self._tx.send((name, args))
            ok, value = self._rx.recv()
        except (BrokenPipeError, EOFError, ConnectionResetError) as e:
            raise RuntimeError(f"arm_reach search process (pid {self.proc.pid}) died during {name!r}: "
                               f"returncode {self.proc.poll()}") from e
        if not ok:
            raise RuntimeError(f"arm_reach search process: {value}")
        return value

    def search(self, C: np.ndarray, F: np.ndarray | None = None, gate: bool = False) -> ArmReach:
        return self._call("search", np.asarray(C, dtype=float), None if F is None else np.asarray(F, dtype=float),
                          bool(gate))

    def chain_at_base(self, C: np.ndarray, T_L_base: np.ndarray, table_below_shoulder: float):
        return self._call("chain_at_base", np.asarray(C, dtype=float), np.asarray(T_L_base, dtype=float),
                          float(table_below_shoulder))

    def close(self) -> None:
        self._tx.close()                         # the server sees EOF and exits
        try:
            self.proc.wait(timeout=10)
        except Exception:                        # noqa: BLE001 - a stuck server is killed
            self.proc.kill()


def _serve(rfd: int, wfd: int, driver_overrides_deg: dict | None = None) -> None:
    """The search process: build the ReachSearch, then answer requests until EOF."""
    from multiprocessing.connection import Connection
    rx, tx = Connection(rfd, writable=False), Connection(wfd, readable=False)
    s = ReachSearch({k: tuple(v) for k, v in (driver_overrides_deg or {}).items()} or None)
    info = {"shoulder_z": s.shoulder_z, "lo": s._lo.tolist(), "hi": s._hi.tolist(), "box": BOX}
    while True:
        try:
            name, args = rx.recv()
        except EOFError:
            return
        try:
            if name not in ("info", "search", "chain_at_base"):
                raise ValueError(f"unknown request {name!r}")
            tx.send((True, info if name == "info" else getattr(s, name)(*args)))
        except Exception as e:                   # noqa: BLE001 - handed to the client
            tx.send((False, f"{type(e).__name__}: {e}"))


@functools.lru_cache(maxsize=1)
def searcher() -> SearchProcess:
    """This process's client of the search process (started on first use, ~10 s; closed at exit)."""
    import atexit
    sp = SearchProcess()
    atexit.register(sp.close)
    return sp


def episode_reach(plan, rig, gate: bool = False) -> ArmReach:
    """Placement search of a planned episode (the floating Grabette's plan, rig = its recording
    rig): its control frame trajectory through the rig's pose frame (rig.P_in_pose_frame); gate: with
    the collision gate (spec arm_collision_gate), on the plan's finger angles."""
    return searcher().search(control_trajectory(plan, rig), finger_trajectory(plan), gate=gate)


if __name__ == "__main__":
    import json
    import sys

    # the package's module, not this __main__ copy: the replies must unpickle as
    # grabette_simgen.arm_reach.ArmReach in the client
    from grabette_simgen.arm_reach import _serve as serve
    serve(int(sys.argv[1]), int(sys.argv[2]), json.loads(sys.argv[3]) if len(sys.argv) > 3 else None)
