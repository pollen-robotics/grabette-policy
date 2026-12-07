"""#42 D1: per arm run, after/ (S1) vs d1/: placements changed, success per seed; and d1/ vs a
re-run of D1 (determinism). Usage: python d1_placements.py [RERUN_DIR]"""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent


def eps(d, run):
    return {f.name: json.loads(f.read_text()) for f in sorted((Path(d) / run / "episodes").glob("*.json"))}


def place(e):
    p = e["arm"]["placement"]
    return (p.get("nominal"), p.get("delta"), (p.get("per_episode") or {}).get("placement"))


def main():
    rerun = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    for run in ("arm_stored", "arm_t23", "arm_search"):
        a, b = eps(H / "after", run), eps(H / "d1", run)
        changed = [n for n in a if place(a[n]) != place(b[n])]
        flips = [f"{n}: {a[n]['success']} -> {b[n]['success']}" for n in a if a[n]["success"] != b[n]["success"]]
        print(f"{run}: placements changed {len(changed)}/{len(a)} {changed}; success "
              f"{sum(e['success'] for e in a.values())} -> {sum(e['success'] for e in b.values())}; flips {flips}")
        if rerun:
            r = eps(rerun, run)
            same = sum({k: v for k, v in b[n].items() if k != "wall_s"} ==
                       {k: v for k, v in r[n].items() if k != "wall_s"} for n in b)
            print(f"   determinism: d1 stored vs D1 re-run: {same}/{len(b)} identical; success "
                  f"{sum(e['success'] for e in r.values())}; reasons changed "
                  f"{[n for n in b if b[n]['reason'] != r[n]['reason']]}")
            dmax = {}
            for n in b:
                for k in ("track_pos_mm", "track_rot_deg"):
                    for s in ("p50", "p95", "max"):
                        dmax[f"{k}.{s}"] = max(dmax.get(f"{k}.{s}", 0.0), abs(b[n][k][s] - r[n][k][s]))
                dmax["max_lift.cube"] = max(dmax.get("max_lift.cube", 0.0),
                                            abs(b[n]["max_lift"]["cube"] - r[n]["max_lift"]["cube"]))
                dmax["max_table_penetration"] = max(dmax.get("max_table_penetration", 0.0),
                                                    abs(b[n]["max_table_penetration"] - r[n]["max_table_penetration"]))
            print("   max |delta|:", {k: float(f"{v:.3g}") for k, v in dmax.items()})


if __name__ == "__main__":
    main()
