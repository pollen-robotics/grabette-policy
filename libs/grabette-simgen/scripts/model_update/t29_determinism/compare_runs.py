"""Old vs new eval run dirs: success / clean counts, excluded seeds, and per-episode changes
(placement, success). Usage: python compare_runs.py OLD_RUN NEW_RUN [label]"""
import json
import sys
from pathlib import Path

old, new = Path(sys.argv[1]), Path(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else new.name


def load(d):
    s = json.loads((d / "summary.json").read_text())
    eps = {f.name: json.loads(f.read_text()) for f in sorted((d / "episodes").glob("*.json"))}
    return s, eps


so, eo = load(old)
sn, en = load(new)
excl = lambda s: len(s.get("unreachable_arm_seeds", [])) + len(s.get("invalid_start_seeds", []))  # noqa: E731
same_pl = diff_pl = flips_up = flips_down = 0
for k, a in eo.items():
    b = en.get(k)
    if b is None:
        continue
    pa, pb = (a.get("arm") or {}).get("placement"), (b.get("arm") or {}).get("placement")
    if pa == pb:
        same_pl += 1
    else:
        diff_pl += 1
    sa, sb = bool(a.get("success")), bool(b.get("success"))
    flips_up += (not sa) and sb
    flips_down += sa and not sb
print(f"{label}: old {so['successes']}/{so['episodes']} task, {so['clean_successes']} clean, excluded {excl(so)} | "
      f"new {sn['successes']}/{sn['episodes']} task, {sn['clean_successes']} clean, excluded {excl(sn)} | "
      f"episodes: placement same {same_pl}, differs {diff_pl}; success fail->ok {flips_up}, ok->fail {flips_down}")
