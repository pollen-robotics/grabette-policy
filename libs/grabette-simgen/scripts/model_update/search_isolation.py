"""S1 fix 1 (I2): why searched placements move although the placement anchor is the pre-#42 one.

For each seed of before/arm_search, the chain (Retargeter, driver-aware IK, ReachSearch) of the
seed's episode at the BEFORE placement, on today's model: feasible? its min joint margin vs the one
recorded before. The anchor is identical (test_placement_anchor_is_the_pre_s1_one, 0.027 mm), so a
margin change is the model's (N2: wrist pitch 0.36 deg, roll zero 0.124 deg, URDF ranges, links);
the search's thresholds (MARGIN_GOOD, the climb's margin comparisons) turn such changes into other
placements.

Usage: python search_isolation.py   (one line per seed, printed and written to after/search_isolation.txt)
"""
import json
from pathlib import Path

import grabette_simgen
import numpy as np

from grabette_simgen.arm_reach import MARGIN_GOOD, control_trajectory, searcher
from grabette_simgen.grounding import load_grounding
from grabette_simgen.runner import plan_episode, sample_episode
from grabette_simgen.spec import load_task

H = Path(__file__).resolve().parent


def main():
    task = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
    spec = load_task(task)
    g = load_grounding(task, spec)
    sp = searcher()
    lines = [f"MARGIN_GOOD {MARGIN_GOOD}"]
    for f in sorted((H / "before" / "arm_search" / "episodes").glob("*.json")):
        d = json.loads(f.read_text())
        b = d["arm"]["placement"]["per_episode"]
        a = json.loads((H / "after" / "arm_search" / "episodes" / f.name).read_text())["arm"]["placement"]["per_episode"]
        scene, _, style = sample_episode(spec, g, d["seed"], g.rig)
        plan = plan_episode(spec, scene, style, g.rig.scene_xml)
        C = control_trajectory(plan, g.rig)
        p = b["placement"]
        r = sp.chain_at_base(C, np.array(b["T_L_base"]), p["table_below_shoulder"])
        moved = "same" if a["placement"] == p else "moved"
        lines.append(f"{d['seed']} {moved:5s} before {b['stage']:5s} margin {b['min_joint_margin']:.3f}; "
                     f"today at that base: ok {r.ok} margin {r.min_joint_margin:.3f}; after {a['stage']:5s} "
                     f"margin {a['min_joint_margin']:.3f}")
    sp.close()
    text = chr(10).join(lines) + chr(10)
    (H / "after" / "search_isolation.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
