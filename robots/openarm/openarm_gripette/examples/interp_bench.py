"""Real-arm bench of the joint setpoint interpolator (exp vs ff2), no policy, about 1 minute per run.

Why: in sim, ff2 (critically damped 2nd order + velocity feedforward, gripette_core.arm_service) removes most
of the ~70 ms lag of the default exponential filter and raised ACT on the arm from 54 to 66 %. Before making it
the server default, check on the real arm that it tracks better AND does not overshoot, buzz, or keep moving
after the commands stop.

How: start grpc_server_real.py with --interp_mode exp, run this script; restart the server with
--interp_mode ff2, run it again; then compare the two JSON files:

  uv run python examples/interp_bench.py --arm_addr HOST:50052 --out bench_exp     # server: --interp_mode exp
  uv run python examples/interp_bench.py --arm_addr HOST:50052 --out bench_ff2     # server: --interp_mode ff2
  uv run python examples/interp_bench.py --compare bench_exp.json bench_ff2.json

The arm moves only along ONE horizontal axis of the robot BASE frame (--axis, default y), at most --amplitude_mm (default 40 mm) from
where it starts, and always comes back to the start. Put it in a free pose with that much room on both sides.
The script asks for Enter before moving. Ctrl+C or a crash disables torque (the arm FALLS, see _torque_guard).

Segments (commands at --fps, 30 Hz = the ACT rate; all translational, no rotation):
  hold      2 s still: baseline jitter;
  step      one jump of --step_mm (default 5 mm), hold 1.5 s, jump back, hold 1.5 s: overshoot / ringing;
  ramp v    out to +A and back to -A and to 0 at v = 0.03, 0.06, 0.10 m/s, 1 s holds at the ends: lag;
  pause     ramp out at 0.06 m/s, commands STOP mid-way for 1.5 s, then a ramp back: run-on after a gap;
  sine      A/2 amplitude at 0.5 Hz for 6 s: lag and smoothness on a continuous motion.
The measured pose is polled in a separate thread at --poll_hz (default 100 Hz).

Metrics per segment (all from GetArmState, so the measured pose vs the commanded target):
  lag_ms      time shift of the commanded path that best matches the measured one;
  err_p95_mm  unshifted tracking error, 95th percentile, while commanded motion;
  overshoot_mm  how far the measured pose goes past the commanded end point on the holds;
  runon_mm    (pause) how far the arm keeps moving after the last command before the gap;
  jitter_mm   (hold) peak-to-peak of the measured pose while still;
  jerk        RMS third derivative of the measured joints (rad/s^3, max over joints): buzz / roughness.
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

MAX_SPEED_M_S = 0.10      # hard cap on commanded speed (same order as cartesian_sinusoid's 4 mm/step at 10 Hz)
MAX_STEP_MM = 10.0        # hard cap on the one-shot step
MAX_AMPLITUDE_MM = 60.0   # hard cap on the excursion from the start pose
RAMP_SPEEDS = (0.03, 0.06, 0.10)


def parse_args():
    p = argparse.ArgumentParser(description="exp vs ff2 interpolator bench on the real arm")
    p.add_argument("--arm_addr", type=str, default="localhost:50052")
    p.add_argument("--out", type=str, help="output prefix: writes OUT.json (metrics) and OUT.csv (raw samples)")
    p.add_argument("--axis", type=str, default="y", choices=["x", "y"], help="horizontal axis of the robot base frame to move along")
    p.add_argument("--amplitude_mm", type=float, default=40.0)
    p.add_argument("--step_mm", type=float, default=5.0)
    p.add_argument("--fps", type=float, default=30.0, help="command rate (30 Hz = the ACT policy rate)")
    p.add_argument("--poll_hz", type=float, default=100.0)
    p.add_argument("--yes", action="store_true", help="do not ask for Enter before moving")
    p.add_argument("--compare", nargs="+", metavar="JSON", help="print the metrics of these runs side by side")
    add_keep_torque_arg(p)
    return p.parse_args()


def build_reference(a: float, step: float, fps: float):
    """The commanded offset along the axis (m) per command tick, and a segment label per tick.

    None in the offsets means "send nothing this tick" (the pause segment)."""
    dt = 1.0 / fps
    offs, labels = [], []

    def hold(x, s, label):
        n = round(s * fps)
        offs.extend([x] * n)
        labels.extend([label] * n)

    def ramp(x0, x1, v, label):
        n = max(1, int(np.ceil(abs(x1 - x0) / (v * dt))))
        offs.extend(x0 + (x1 - x0) * (i + 1) / n for i in range(n))
        labels.extend([label] * n)

    hold(0.0, 2.0, "hold")
    hold(step, 1.5, "step")
    hold(0.0, 1.5, "step")
    for v in RAMP_SPEEDS:
        lab = f"ramp {v:.2f}"
        ramp(0.0, a, v, lab)
        hold(a, 1.0, lab)
        ramp(a, -a, v, lab)
        hold(-a, 1.0, lab)
        ramp(-a, 0.0, v, lab)
        hold(0.0, 1.0, lab)
    # pause: ramp to a/2, then no commands for 1.5 s, then back to 0
    ramp(0.0, a / 2, 0.06, "pause")
    offs.extend([None] * round(1.5 * fps))
    labels.extend(["pause"] * round(1.5 * fps))
    ramp(a / 2, 0.0, 0.06, "pause")
    hold(0.0, 1.0, "pause")
    n = round(6.0 * fps)
    t = np.arange(1, n + 1) / fps
    env = np.minimum(1.0, np.minimum(t, t[-1] - t + 1 / fps) / 1.0)     # 1 s ramp in/out of the amplitude
    offs.extend((env * (a / 2) * np.sin(2 * np.pi * 0.5 * t)).tolist())
    labels.extend(["sine"] * n)
    hold(0.0, 1.0, "sine")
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


def segment_metrics(tc, cmd, tm, meas, q, label_mask_t):
    """Metrics of one segment. tc/cmd: command times and commanded offsets (m, NaN in a gap);
    tm/meas/q: measured times, offsets (m), joints; label_mask_t: (t_start, t_end) of the segment."""
    t0, t1 = label_mask_t
    sel = (tm >= t0) & (tm <= t1 + 0.5)                     # +0.5 s to see the settling after the segment
    t, x = tm[sel], meas[sel]
    # the commanded target as a step function of time (the server integrates deltas, so it holds in a gap)
    ok = ~np.isnan(cmd)
    idx = np.searchsorted(tc[ok], t, side="right") - 1
    xc = np.where(idx >= 0, cmd[ok][np.clip(idx, 0, None)], 0.0)
    moving_c = np.r_[False, np.abs(np.diff(xc)) > 1e-6]
    moving = np.convolve(moving_c, np.ones(5), "same") > 0    # in motion, with a small margin
    out = {}
    if moving.any():
        best, lag = np.inf, 0.0
        for tau in np.arange(-0.05, 0.3001, 0.005):
            ref = np.interp(t - tau, t, xc)
            e = np.abs(x - ref)[moving].mean()
            if e < best:
                best, lag = e, tau
        out["lag_ms"] = 1e3 * lag
        out["err_p95_mm"] = 1e3 * float(np.percentile(np.abs(x - xc)[moving], 95))
        # overshoot: on each still stretch after motion, how far the measured pose goes past the target, along
        # the direction of the motion that just ended
        over = 0.0
        edges = np.flatnonzero(np.diff(moving.astype(int)) == -1)
        for e in edges:
            d = np.sign(xc[e] - xc[max(0, e - 10)])
            if d == 0:
                continue
            still = (t > t[e]) & (t <= t[e] + 1.0)              # the next second
            over = max(over, float(((x[still] - xc[e]) * d).max(initial=0.0)))
        out["overshoot_mm"] = 1e3 * over
    else:
        out["jitter_mm"] = 1e3 * float(np.ptp(x))
    if len(t) > 8:
        dtm = np.median(np.diff(t))
        j = np.diff(q[sel], 3, axis=0) / dtm ** 3
        out["jerk"] = float(np.sqrt((j ** 2).mean(axis=0)).max())
    return out


def pause_runon(tc, cmd, tm, meas):
    """Pause segment: how far the arm moves past the last commanded target before the gap, during the gap."""
    gap = np.flatnonzero(np.isnan(cmd))
    t_last, x_last = tc[gap[0] - 1], cmd[gap[0] - 1]
    in_gap = (tm > t_last) & (tm <= tc[gap[-1]])
    d = np.sign(cmd[gap[0] - 1] - cmd[gap[0] - 5])
    return 1e3 * float(((meas[in_gap] - x_last) * d).max(initial=0.0))


def run_bench(args):
    a = args.amplitude_mm / 1000.0
    step = args.step_mm / 1000.0
    if args.amplitude_mm > MAX_AMPLITUDE_MM or args.step_mm > MAX_STEP_MM:
        raise SystemExit(f"amplitude <= {MAX_AMPLITUDE_MM} mm and step <= {MAX_STEP_MM} mm")
    offs, labels = build_reference(a, step, args.fps)
    # Safety: every command-to-command change is either the one-shot step or within MAX_SPEED_M_S.
    steps = np.abs(np.diff([0.0] + [o for o in offs if o is not None]))
    if ((steps * args.fps > MAX_SPEED_M_S * 1.001) & (np.abs(steps - step) > 1e-9)).any():
        raise SystemExit(f"reference exceeds {MAX_SPEED_M_S} m/s; lower --amplitude_mm")
    ax = {"x": 0, "y": 1}[args.axis]
    logger.info(f"{len(offs) / args.fps:.0f} s of motion on {args.axis}, +-{args.amplitude_mm:.0f} mm, "
                f"step {args.step_mm:.0f} mm, commands at {args.fps:.0f} Hz")

    channel = grpc.insecure_channel(args.arm_addr)
    stub = arm_pb2_grpc.ArmServiceStub(channel)
    stub.Ping(arm_pb2.ArmPingRequest())
    s = stub.GetArmState(arm_pb2.GetArmStateRequest())
    start = np.array([s.x, s.y, s.z])
    # SendCartesianDelta deltas are in the control frame (rotated by the target orientation, which stays at
    # the start one since no rotation is commanded); GetArmState reports that frame's pose in the base frame.
    # So a base-frame direction u is commanded as R0^T u.
    u = np.zeros(3)
    u[ax] = 1.0
    u_local = rotation_6d_to_matrix(np.array(s.r6d)).T @ u
    logger.info(f"connected to {args.arm_addr}; start pose {start.round(4).tolist()}")
    if not args.yes:
        input(f"The arm will move +-{args.amplitude_mm:.0f} mm along {args.axis}. Press Enter to start, Ctrl+C to quit. ")

    t0 = time.perf_counter()
    poller = Poller(stub, args.poll_hz, t0)
    poller.start()
    tc, cmd = [], []
    prev = 0.0
    dt = 1.0 / args.fps
    try:
        for i, o in enumerate(offs):
            tick = t0 + i * dt
            time.sleep(max(0.0, tick - time.perf_counter()))
            tc.append(time.perf_counter() - t0)
            if o is None:                       # gap: send nothing
                cmd.append(np.nan)
                continue
            d = (o - prev) * u_local
            prev = o
            r = stub.SendCartesianDelta(arm_pb2.CartesianDelta(dx=float(d[0]), dy=float(d[1]), dz=float(d[2]), dr6d=[0.0] * 6))
            if not r.success:
                logger.warning(f"t={tc[-1]:.2f}s command rejected: {r.error}")
            cmd.append(o)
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
    disp = np.array(poller.pos) - start
    meas = disp @ u                                     # along the axis
    q = np.array(poller.q)
    off_axis_mm = 1e3 * float(np.linalg.norm(disp - np.outer(meas, u), axis=1).max())
    results = {}
    lab = np.array(labels)
    for name in dict.fromkeys(labels):
        ii = np.flatnonzero(lab == name)
        results[name] = segment_metrics(tc, cmd, tm, meas, q, (tc[ii[0]], tc[ii[-1]]))
    results["pause"]["runon_mm"] = pause_runon(tc, cmd, tm, meas)
    ii = np.flatnonzero(lab == "hold")                 # still: jitter over the hold itself only
    h = (tm >= tc[ii[0]]) & (tm <= tc[ii[-1]])
    results["hold"] = {"jitter_mm": 1e3 * float(np.ptp(meas[h])),
                       "jerk": segment_metrics(tc, cmd, tm, meas, q, (tc[ii[0]], tc[ii[-1]] - 0.5))["jerk"]}
    poll_hz = (len(tm) - 1) / (tm[-1] - tm[0])
    out = {"arm_addr": args.arm_addr, "axis": args.axis, "fps": args.fps, "poll_hz_achieved": round(poll_hz, 1),
           "off_axis_max_mm": round(off_axis_mm, 2), "segments": results}
    print(json.dumps(out, indent=1))
    if args.out:
        with open(args.out + ".json", "w") as f:
            json.dump(out, f, indent=1)
        with open(args.out + ".csv", "w") as f:
            f.write("source,t,offset_m," + ",".join(f"q{i}" for i in range(q.shape[1])) + "\n")
            for t, c in zip(tc, cmd):
                f.write(f"cmd,{t:.4f},{c:.6f}\n")
            for t, x, qq in zip(tm, meas, q):
                f.write(f"meas,{t:.4f},{x:.6f}," + ",".join(f"{v:.5f}" for v in qq) + "\n")
        logger.info(f"wrote {args.out}.json and {args.out}.csv")


def compare(paths):
    runs = [(p, json.load(open(p))) for p in paths]
    segs = list(runs[0][1]["segments"])
    keys = ("lag_ms", "err_p95_mm", "overshoot_mm", "runon_mm", "jitter_mm", "jerk")
    print(f"{'segment':12s} {'metric':13s} " + " ".join(f"{p[-22:]:>22s}" for p, _ in runs))
    for s in segs:
        for k in keys:
            vals = [r["segments"].get(s, {}).get(k) for _, r in runs]
            if all(v is None for v in vals):
                continue
            print(f"{s:12s} {k:13s} " + " ".join(f"{v:22.1f}" if v is not None else f"{'-':>22s}" for v in vals))
    print("off-axis max mm: " + "  ".join(f"{r['off_axis_max_mm']:.1f}" for _, r in runs))


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    if args.compare:
        compare(args.compare)
    else:
        run_bench(args)


if __name__ == "__main__":
    main()
