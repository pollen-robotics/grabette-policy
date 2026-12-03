"""paired_eval.py RUN_A RUN_B (two `simgen eval` output dirs on the same seeds; Task 28):
a paired per-seed comparison of A and B.

Prints, for each run: task / clean success with the 95 % Wilson interval, arm_collision, table
contact episodes, failure reasons; then over the seeds valid in both: the 2x2 table (both / only A /
only B / neither) for task and clean success with the exact McNemar p (two-sided binomial test on
the discordant seeds), and whether each seed's arm placement (OpenArm per_episode search) is the
same in both runs."""
import json
import sys
from math import comb
from pathlib import Path

INVALID = ("start_penetration", "start_infeasible", "unreachable_arm")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """As simeval.wilson (kept here so the script needs no simgen import)."""
    if n == 0:
        return 0.0, 1.0
    p, den = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p: binomial(b + c, 1/2) test of the discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(run: Path) -> dict:
    return {e["seed"]: e for e in (json.loads(p.read_text()) for p in sorted((run / "episodes").glob("*.json")))}


def contact_frames(e: dict) -> int:
    """Table-contact frames > 1 mm; 0 for an episode json written before table contact was recorded."""
    return (e.get("table_contact") or {}).get("frames", 0)


def clean(e: dict) -> bool:
    return e["success"] and contact_frames(e) == 0


def describe(name: str, eps: dict) -> None:
    valid = [e for e in eps.values() if e["reason"] not in INVALID]
    n, k, kc = len(valid), sum(e["success"] for e in valid), sum(clean(e) for e in valid)
    reasons: dict = {}
    for e in valid:
        if not e["success"]:
            reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    lo, hi = wilson(k, n)
    clo, chi = wilson(kc, n)
    print(f"{name}: task {k}/{n} = {k / n:.1%} (CI {lo:.1%}-{hi:.1%}), clean {kc}/{n} = {kc / n:.1%} "
          f"(CI {clo:.1%}-{chi:.1%}), arm_collision {reasons.get('arm_collision', 0)}, "
          f"table contact {sum(contact_frames(e) > 0 for e in valid)}, "
          f"excluded {sorted(e['seed'] for e in eps.values() if e['reason'] in INVALID)}")
    print("   failures:", dict(sorted(reasons.items(), key=lambda kv: -kv[1])))


def paired(a: dict, b: dict, key, label: str) -> None:
    seeds = sorted(s for s in set(a) & set(b) if a[s]["reason"] not in INVALID and b[s]["reason"] not in INVALID)
    both = [s for s in seeds if key(a[s]) and key(b[s])]
    only_a = [s for s in seeds if key(a[s]) and not key(b[s])]
    only_b = [s for s in seeds if key(b[s]) and not key(a[s])]
    neither = [s for s in seeds if not key(a[s]) and not key(b[s])]
    print(f"{label} over {len(seeds)} seeds: both {len(both)}, only A {len(only_a)}, only B {len(only_b)}, "
          f"neither {len(neither)}; McNemar exact p = {mcnemar_exact(len(only_a), len(only_b)):.3f}")
    print(f"   only A: {only_a}")
    print(f"   only B: {only_b}")


def placement(e: dict, whole: bool = False):
    """The seed's searched arm placement (x, y, psi, table depth; Task 27's criterion), or the whole
    search result (incl. its float diagnostics) when whole, as comparable JSON."""
    pe = ((e.get("arm") or {}).get("placement") or {}).get("per_episode") or {}
    return json.dumps(pe if whole else pe.get("placement"), sort_keys=True)


def main(run_a: Path, run_b: Path) -> None:
    a, b = load(run_a), load(run_b)
    describe(f"A {run_a.name}", a)
    describe(f"B {run_b.name}", b)
    paired(a, b, lambda e: e["success"], "task success")
    paired(a, b, clean, "clean success")
    common = sorted(set(a) & set(b))
    diff = [s for s in common if placement(a[s]) != placement(b[s])]
    print(f"arm placement identical on {len(common) - len(diff)}/{len(common)} common seeds; differs: {diff}")
    whole = [s for s in common if placement(a[s], True) != placement(b[s], True)]
    print(f"whole placement search result bitwise identical on {len(common) - len(whole)}/{len(common)}; "
          f"differs: {whole}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
