"""S1 (#42) gate: run every before/after comparison and write after/gate.txt.

geom_diff.py (geometry, collision gate), eval_diff.py for the four replays (floating, arm with
stored / searched / t23 placements), tests_diff.py (suites). Usage: python gate.py
"""
import subprocess
import sys
from pathlib import Path

H = Path(__file__).resolve().parent


def run(*args) -> str:
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, check=True).stdout


def main():
    out = ["# geometry (snapshot_geom.py)", run(H / "geom_diff.py", H / "before/geom", H / "after/geom")]
    for r in ("floating", "arm_stored", "arm_search", "arm_t23"):
        out += [f"# replay {r} (eval_diff.py)", run(H / "eval_diff.py", H / "before" / r, H / "after" / r)]
    out += ["# tests (tests_diff.py)", run(H / "tests_diff.py", "-v")]
    (H / "after" / "gate.txt").write_text("\n".join(out))
    print("wrote", H / "after" / "gate.txt")


if __name__ == "__main__":
    main()
