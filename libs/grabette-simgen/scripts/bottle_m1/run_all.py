"""Bottle M1 (Task 3, step 5): the batch run, with the fitted parameters, over the 25 lenient episodes.

Configurations (each into OUT/<name>/, replay_bimanual.replay_many, full episodes):
  recorded, anchored               : fingers as recorded (+ squeeze), the two modes;
  recorded_open, anchored_open     : the control, right fingers open from the approach;
  recorded_sqalt, anchored_sqalt   : the same parameters with the other squeeze_rad (0.1 if the
                                     fit chose 0, else 0): the squeeze's effect.
Videos: VIDEOS evenly spaced replayable episodes are only chosen here (params.json); they are
rendered in a separate serial pass (one GPU render job at a time, not alongside other GPU jobs):
  simgen replay-bimanual FUSED --episodes <them> --out OUT/videos_<mode> [--anchor-right-on-cap]
  --params '<params>' --video 6 --workers 1

Usage: python run_all.py GRID_JSON OUT_DIR [--workers 3] [--fused DIR]
"""
import argparse
import json
import os
from pathlib import Path

FUSED = Path("/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/t35_bottle_fused")
VIDEOS = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fused", type=Path, default=FUSED)
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    from grabette_simgen import replay_bimanual as rb
    from grabette_simgen.replay import evenly_spaced
    g = json.loads(a.grid.read_text())
    params = g["points"][g["best"]]["params"]
    eps = g["lenient"]
    ok = [e for e in eps if str(e) not in g["rejected"] and e not in g["rejected"]]
    vids = [ok[i] for i in evenly_spaced(len(ok), VIDEOS)]
    alt = 0.1 if params["squeeze_rad"] == 0.0 else 0.0
    configs = {
        "recorded": dict(anchor_right_on_cap=False, fingers_open=False, params=params),
        "anchored": dict(anchor_right_on_cap=True, fingers_open=False, params=params),
        "recorded_open": dict(anchor_right_on_cap=False, fingers_open=True, params=params),
        "anchored_open": dict(anchor_right_on_cap=True, fingers_open=True, params=params),
        "recorded_sqalt": dict(anchor_right_on_cap=False, fingers_open=False, params={**params, "squeeze_rad": alt}),
        "anchored_sqalt": dict(anchor_right_on_cap=True, fingers_open=False, params={**params, "squeeze_rad": alt}),
    }
    for name, kw in configs.items():
        rows = rb.replay_many(a.fused, eps, a.out / name, workers=a.workers, **kw)
        s = rb.summary(rows)
        print(f"{name}: {s['success']}/{s['replayed']} (90 deg {s['success_90']}), rejected {len(s['rejected'])}",
              flush=True)
    (a.out / "params.json").write_text(json.dumps({"params": params, "videos": vids, "squeeze_alt": alt}, indent=1))


if __name__ == "__main__":
    main()
