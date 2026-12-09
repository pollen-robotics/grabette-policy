"""Bottle M1 (Task 3, step 5): the batch run, with the fitted parameters, over the lenient episodes.

Parameters: the committed fitted set (params_fitted.json next to this script, = replay_bimanual.
DEFAULT_PARAMS) unless --params gives another JSON file.
Configurations (each into OUT/<name>/, replay_bimanual.replay_many, full episodes):
  recorded, anchored               : fingers as recorded (+ squeeze), the two modes;
  recorded_open, anchored_open     : the control, right fingers open from the approach;
  recorded_sqalt, anchored_sqalt   : the same parameters with the other squeeze_rad (0.1 if the
                                     fit chose 0, else 0): the squeeze's effect.
Videos: VIDEOS evenly spaced REPLAYED episodes are only chosen here (params.json); they are
rendered in a separate serial pass (one GPU render job at a time, not alongside other GPU jobs):
  simgen replay-bimanual FUSED --episodes <them> --out OUT/videos_<mode> [--anchor-right-on-cap]
  --video 6 --workers 1

Usage: python run_all.py OUT_DIR --fused DIR [--params FILE] [--workers 3]
"""
import argparse
import json
import os
from pathlib import Path

PARAMS = Path(__file__).with_name("params_fitted.json")
VIDEOS = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--fused", type=Path, required=True, help="the fused episodes (sim_data/t35_bottle_fused)")
    ap.add_argument("--params", type=Path, default=PARAMS)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    from grabette_simgen import replay_bimanual as rb
    from grabette_simgen.replay import evenly_spaced
    params = json.loads(a.params.read_text())
    eps = rb.lenient_episodes(a.fused)
    alt = 0.1 if params["squeeze_rad"] == 0.0 else 0.0
    configs = {
        "recorded": dict(anchor_right_on_cap=False, fingers_open=False, params=params),
        "anchored": dict(anchor_right_on_cap=True, fingers_open=False, params=params),
        "recorded_open": dict(anchor_right_on_cap=False, fingers_open=True, params=params),
        "anchored_open": dict(anchor_right_on_cap=True, fingers_open=True, params=params),
        "recorded_sqalt": dict(anchor_right_on_cap=False, fingers_open=False, params={**params, "squeeze_rad": alt}),
        "anchored_sqalt": dict(anchor_right_on_cap=True, fingers_open=False, params={**params, "squeeze_rad": alt}),
    }
    played = None
    for name, kw in configs.items():
        rows = rb.replay_many(a.fused, eps, a.out / name, workers=a.workers, **kw)
        s = rb.summary(rows)
        played = played or [r["episode"] for r in rows if r["episode"] not in s["rejected"]]
        print(f"{name}: {s['success']}/{s['replayed']} ({s['success_no_overrun']} without cap_overrun; "
              f"90 deg {s['success_90']}), rejected {len(s['rejected'])}", flush=True)
    vids = [played[i] for i in evenly_spaced(len(played), VIDEOS)]
    (a.out / "params.json").write_text(json.dumps({"params": params, "videos": vids, "squeeze_alt": alt}, indent=1))
    print("videos:", vids)


if __name__ == "__main__":
    main()
