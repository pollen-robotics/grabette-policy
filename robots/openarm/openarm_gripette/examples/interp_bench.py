"""Real-arm bench of the joint setpoint interpolator (exp vs ff2): a square at the home pose, about 1 minute per run.

Why: in sim, ff2 (critically damped 2nd order + velocity feedforward, gripette_core.arm_service) removes most
of the ~70 ms lag of the default exponential filter and raised ACT on the arm from 54 to 66 %. Before making it
the server default, check on the real arm that it tracks better AND does not overshoot at corners, buzz, or keep
moving after the commands stop.

How:
  1. Bring the arm to its home pose with reset_arm.py (its waypoints avoid the table). This script does not home
     the arm: the server's Reset is a straight joint-space move from wherever the arm is.
  2. Server with --interp_mode exp:   uv run python examples/interp_bench.py --arm_addr HOST:50052 --out bench_exp
  3. Restart it with --interp_mode ff2: uv run python examples/interp_bench.py --arm_addr HOST:50052 --out bench_ff2
  4. uv run python examples/interp_bench.py --compare bench_exp.json bench_ff2.json

Motion: the control frame P moves in the HORIZONTAL plane of the robot base frame (x, y), orientation and height
held, inside a square of side --side_mm (default 50 mm) CENTRED on the start pose, so at most +-25 mm in x and y
(+-35 mm on the diagonal). It always comes back to the start. The script asks for Enter before moving; Ctrl+C or
a crash disables torque (the arm FALLS, see _torque_guard).

Segments (commands at --fps, 30 Hz = the ACT rate):
  hold      2 s still: baseline jitter;
  step      one jump of --step_mm (default 5 mm) along +x, hold 1.5 s, jump back, hold 1.5 s: overshoot / ringing;
  square v  the square at v = 0.03, 0.06, 0.10 m/s, 0.5 s still at each corner: lag, corner overshoot;
  pause     the first half-edge at 0.06 m/s, then NO commands for 1.5 s, then the rest: run-on after a gap.
The measured pose is polled in a separate thread at --poll_hz (default 100 Hz).

Metrics per segment (from GetArmState: the measured pose vs the commanded target):
  lag_ms        time shift of the commanded path that best matches the measured one;
  err_p95_mm    unshifted tracking error (3D), 95th percentile, while the command moves;
  overshoot_mm  how far the arm goes past a stop point (corner, step end) along the incoming direction;
  runon_mm      (pause) how far the arm keeps moving past the last command during the gap;
  jitter_mm     (hold) peak-to-peak of the measured position while still;
  jerk          RMS third derivative of the measured joints (rad/s^3, max over joints): buzz / roughness.
Also off_plane_mm: the largest height change (the path should stay flat).
"""

import argparse
import json
import logging
import threading
import time

import grpc
import numpy as np
from gripette_core.rotation import rotation_6d_to_matrix
from openarm_gripette_simu.proto import arm_pb2, arm_pb2_grpc

from _torque_guard import abort_torque_off, add_keep_torque_arg

logger = logging.getLogger(__name__)

MAX_SPEED_M_S = 0.10      # hard cap on commanded speed
MAX_STEP_MM = 10.0        # hard cap on the one-shot step
MAX_SIDE_MM = 80.0        # hard cap on the square side
SQUARE_SPEEDS = (0.03, 0.06, 0.10)
CORNER_HOLD_S = 0.5


def parse_args():
    p = argparse.ArgumentParser(description="exp vs ff2 interpolator bench on the real arm (square at home)")
    p.add_argument("--arm_addr", type=str, default="localhost:50052")
    p.add_argument("--out", type=str, help="output prefix: writes OUT.json (metrics) and OUT.csv (raw samples)")
    p.add_argument("--side_mm", type=float, default=50.0, help="square side, centred on the start pose")
    p.add_argument("--step_mm", type=float, default=5.0)
    p.add_argument("--fps", type=float, default=30.0, help="command rate (30 Hz = the ACT policy rate)")
    p.add_argument("--poll_hz", type=float, default=100.0)
    p.add_argument("--yes", action="store_true", help="do not ask for Enter before moving")
    p.add_argument("--compare", nargs="+", metavar="JSON", help="print the metrics of these runs side by side")
    add_keep_torque_arg(p)
    return p.parse_args()


def build_reference(side: float, step: float, fps: float):
    """Commanded (x, y) offsets from the start (m, base frame) per command tick, and a segment label per tick.

    None means "send nothing this tick" (the pause segment's gap)."""
    dt = 1.0 / fps
    offs, labels = [], []
    cur = np.zeros(2)

    def hold(s, label):
        n = round(s * fps)
        offs.extend([cur.copy()] * n)
        labels.extend([label] * n)

    def move(to, v, label):
        nonlocal cur
        to = np.asarray(to, float)
        n = max(1, int(np.ceil(np.linalg.norm(to - cur) / (v * dt))))
        offs.extend(cur + (to - cur) * (i + 1) / n for i in range(n))
        labels.extend([label] * n)
        cur = to

    def jump(to, label):
        nonlocal cur
        cur = np.asarray(to, float)
        offs.append(cur.copy())
        labels.append(label)

    h = side / 2
    corners = [(h, 0.0), (h, h), (-h, h), (-h, -h), (h, -h), (h, 0.0), (0.0, 0.0)]
    hold(2.0, "hold")
    jump((step, 0.0), "step")
    hold(1.5, "step")
    jump((0.0, 0.0), "step")
    hold(1.5, "step")
    for v in SQUARE_SPEEDS:
        lab = f"square {v:.2f}"
        for c in corners:
            move(c, v, lab)
            hold(CORNER_HOLD_S, lab)
    move((h / 2, 0.0), 0.06, "pause")
    n = round(1.5 * fps)
    offs.extend([None] * n)
    labels.extend(["pause"] * n)
    move((h, 0.0), 0.06, "pause")
    hold(CORNER_HOLD_S, "pause")
    move((0.0, 0.0), 0.06, "pause")
    hold(1.0, "pause")
    return offs, labels


class Poller(threading.Thread):
    """Reads GetArmState at poll_hz into (t, xyz, joints) lists until stopped."""

    def __init__(self, stub, hz, t0):
        super().__init__(daemon=True)
        self.stub, self.dt, self.t0 = stub, 1.0 / hz, t0
        self.t, self.pos, self.q = [], [], []
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            tick = time.perf_counter()
            s = self.stub.GetArmState(arm_pb2.GetArmStateRequest())
            self.t.append(tick - self.t0)
            self.pos.append((s.x, s.y, s.z))
            self.q.append(tuple(s.joint_positions))
            time.sleep(max(0.0, self.dt - (time.perf_counter() - tick)))

    def stop(self):
        self._halt.set()
        self.join()


def commanded_at(tc, cmd, t):
    """The commanded target at times t: the server integrates deltas, so it holds between commands and in a gap."""
    ok = ~np.isnan(cmd[:, 0])
    idx = np.searchsorted(tc[ok], t, side="right") - 1
    return np.where((idx >= 0)[:, None], cmd[ok][np.clip(idx, 0, None)], 0.0)


def segment_metrics(tc, cmd, tm, meas, q, t0, t1):
    """Metrics of one segment [t0, t1] (+0.5 s of settling). meas: measured (x, y, z) offsets from the start (m)."""
    sel = (tm >= t0) & (tm <= t1 + 0.5)
    t, x = tm[sel], meas[sel]
    xc = np.c_[commanded_at(tc, cmd, t), np.zeros(len(t))]        # the command keeps the start height
    moving = np.r_[False, np.linalg.norm(np.diff(xc, axis=0), axis=1) > 1e-6]
    moving = np.convolve(moving, np.ones(5), "same") > 0           # in motion, with a small margin
    out = {}
    if not moving.any():
        out["jitter_mm"] = 1e3 * float(np.linalg.norm(np.ptp(x, axis=0)))
    else:
        best, lag = np.inf, 0.0
        for tau in np.arange(-0.05, 0.3001, 0.005):
            ref = np.stack([np.interp(t - tau, t, xc[:, j]) for j in range(3)], axis=1)
            e = np.linalg.norm(x - ref, axis=1)[moving].mean()
            if e < best:
                best, lag = e, tau
        out["lag_ms"] = 1e3 * lag
        out["err_p95_mm"] = 1e3 * float(np.percentile(np.linalg.norm(x - xc, axis=1)[moving], 95))
        # overshoot at each stop: past the stop point along the incoming direction, until the command moves again
        over = 0.0
        for e in np.flatnonzero(np.diff(moving.astype(int)) == -1):
            d = xc[e] - xc[max(0, e - 10)]
            if np.linalg.norm(d) < 1e-6:
                continue
            d /= np.linalg.norm(d)
            nxt = np.flatnonzero(moving[e + 1:])
            end = t[e + 1 + nxt[0]] if len(nxt) else t[e] + 1.0
            still = (t > t[e]) & (t <= min(end, t[e] + 1.0))
            over = max(over, float(((x[still] - xc[e]) @ d).max(initial=0.0)))
        out["overshoot_mm"] = 1e3 * over
    if len(t) > 8:
        j = np.diff(q[sel], 3, axis=0) / np.median(np.diff(t)) ** 3
        out["jerk"] = float(np.sqrt((j ** 2).mean(axis=0)).max())
    return out


def pause_runon(tc, cmd, tm, meas):
    """Pause segment: how far the arm moves past the last commanded target, along the motion, during the gap."""
    gap = np.flatnonzero(np.isnan(cmd[:, 0]))
    last, prev = cmd[gap[0] - 1], cmd[gap[0] - 5]
    d = np.r_[(last - prev) / np.linalg.norm(last - prev), 0.0]
    in_gap = (tm > tc[gap[0] - 1]) & (tm <= tc[gap[-1]])
    return 1e3 * float(((meas[in_gap] - np.r_[last, 0.0]) @ d).max(initial=0.0))


def run_bench(args):
    if args.side_mm > MAX_SIDE_MM or args.step_mm > MAX_STEP_MM:
        raise SystemExit(f"side <= {MAX_SIDE_MM} mm and step <= {MAX_STEP_MM} mm")
    offs, labels = build_reference(args.side_mm / 1000.0, args.step_mm / 1000.0, args.fps)
    # Safety: every command-to-command change is either the one-shot step or within MAX_SPEED_M_S.
    steps = np.linalg.norm(np.diff(np.array([np.zeros(2)] + [o for o in offs if o is not None]), axis=0), axis=1)
    if ((steps * args.fps > MAX_SPEED_M_S * 1.001) & (np.abs(steps - args.step_mm / 1000.0) > 1e-9)).any():
        raise SystemExit(f"reference exceeds {MAX_SPEED_M_S} m/s")
    logger.info(f"{len(offs) / args.fps:.0f} s of motion: square {args.side_mm:.0f} mm centred on the start pose, "
                f"step {args.step_mm:.0f} mm, commands at {args.fps:.0f} Hz")

    channel = grpc.insecure_channel(args.arm_addr)
    stub = arm_pb2_grpc.ArmServiceStub(channel)
    stub.Ping(arm_pb2.ArmPingRequest())
    s = stub.GetArmState(arm_pb2.GetArmStateRequest())
    start = np.array([s.x, s.y, s.z])
    # SendCartesianDelta deltas are in the control frame (rotated by the target orientation, which stays at the
    # start one since no rotation is commanded); GetArmState reports that frame's pose in the base frame. So a
    # base-frame displacement u is commanded as R0^T u.
    R0T = rotation_6d_to_matrix(np.array(s.r6d)).T
    logger.info(f"connected to {args.arm_addr}; start position {start.round(4).tolist()} m, "
                f"joints {np.round(s.joint_positions, 3).tolist()} rad")
    if not args.yes:
        input(f"The arm will trace a {args.side_mm:.0f} mm horizontal square centred here. "
              "Press Enter to start, Ctrl+C to quit. ")

    t0 = time.perf_counter()
    poller = Poller(stub, args.poll_hz, t0)
    poller.start()
    tc, cmd = [], []
    prev = np.zeros(2)
    dt = 1.0 / args.fps
    try:
        for i, o in enumerate(offs):
            time.sleep(max(0.0, t0 + i * dt - time.perf_counter()))
            tc.append(time.perf_counter() - t0)
            if o is None:                       # gap: send nothing
                cmd.append((np.nan, np.nan))
                continue
            d = R0T @ np.r_[o - prev, 0.0]
            prev = o
            r = stub.SendCartesianDelta(arm_pb2.CartesianDelta(dx=float(d[0]), dy=float(d[1]), dz=float(d[2]),
                                                               dr6d=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))  # identity
            if not r.success:
                logger.warning(f"t={tc[-1]:.2f}s command rejected: {r.error}")
            cmd.append(tuple(o))
        time.sleep(0.5)
    except KeyboardInterrupt:
        logger.info("Interrupted.")
        poller.stop()
        abort_torque_off(stub, args.keep_torque)
        raise SystemExit(1)
    except Exception:
        poller.stop()
        abort_torque_off(stub, args.keep_torque)
        raise
    poller.stop()
    channel.close()

    tc, cmd = np.array(tc), np.array(cmd)
    tm = np.array(poller.t)
    meas = np.array(poller.pos) - start
    q = np.array(poller.q)
    lab = np.array(labels)
    results = {}
    for name in dict.fromkeys(labels):
        ii = np.flatnonzero(lab == name)
        # the hold is judged on itself only (no settling tail: the step starts right after)
        t1 = tc[ii[-1]] - (0.5 if name == "hold" else 0.0)
        results[name] = segment_metrics(tc, cmd, tm, meas, q, tc[ii[0]], t1)
    results["pause"]["runon_mm"] = pause_runon(tc, cmd, tm, meas)
    out = {"arm_addr": args.arm_addr, "side_mm": args.side_mm, "fps": args.fps,
           "poll_hz_achieved": round((len(tm) - 1) / (tm[-1] - tm[0]), 1),
           "off_plane_mm": round(1e3 * float(np.abs(meas[:, 2]).max()), 2), "segments": results}
    print(json.dumps(out, indent=1))
    if args.out:
        with open(args.out + ".json", "w") as f:
            json.dump(out, f, indent=1)
        with open(args.out + ".csv", "w") as f:
            f.write("source,t,dx_m,dy_m,dz_m," + ",".join(f"q{i}" for i in range(q.shape[1])) + "\n")
            for t, c in zip(tc, cmd):
                f.write(f"cmd,{t:.4f},{c[0]:.6f},{c[1]:.6f},0\n")
            for t, x, qq in zip(tm, meas, q):
                f.write(f"meas,{t:.4f},{x[0]:.6f},{x[1]:.6f},{x[2]:.6f}," + ",".join(f"{v:.5f}" for v in qq) + "\n")
        logger.info(f"wrote {args.out}.json and {args.out}.csv")


def compare(paths):
    runs = [(p, json.load(open(p))) for p in paths]
    keys = ("lag_ms", "err_p95_mm", "overshoot_mm", "runon_mm", "jitter_mm", "jerk")
    print(f"{'segment':12s} {'metric':13s} " + " ".join(f"{p[-22:]:>22s}" for p, _ in runs))
    for s in runs[0][1]["segments"]:
        for k in keys:
            vals = [r["segments"].get(s, {}).get(k) for _, r in runs]
            if all(v is None for v in vals):
                continue
            print(f"{s:12s} {k:13s} " + " ".join(f"{v:22.1f}" if v is not None else f"{'-':>22s}" for v in vals))
    print(f"{'off-plane mm':26s} " + " ".join(f"{r['off_plane_mm']:22.1f}" for _, r in runs))


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    if args.compare:
        compare(args.compare)
    else:
        run_bench(args)


if __name__ == "__main__":
    main()
