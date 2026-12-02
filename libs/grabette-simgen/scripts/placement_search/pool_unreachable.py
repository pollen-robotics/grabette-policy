"""Style pool written with the arm_reachable filter (Task 24) vs an older pool: kept count, styles dropped /
added, and the draws the sweep rejected as unreachable_arm by failure (reason, joints at an IK limit).

  pool_unreachable.py STYLE_POOL_JSON REPO_DIR OLD_REF     (e.g. ... style_pool.json $WT 7fd9bca)
"""
import json
import subprocess
import sys
from collections import Counter

new = json.load(open(sys.argv[1]))
old = json.loads(subprocess.run(
    ["git", "-C", sys.argv[2], "show",
     f"{sys.argv[3]}:libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray/style_pool.json"],
    capture_output=True, text=True, check=True).stdout)
p = new["provenance"]
print("kept", p["kept"], "/", p["total"], "spec", p["spec_hash"])
print("not kept", {k: v for k, v in p["per_style_ok"].items() if int(k) not in new["episodes"]})
print("dropped vs old", sorted(set(old["episodes"]) - set(new["episodes"])),
      "added", sorted(set(new["episodes"]) - set(old["episodes"])))
u = p.get("unreachable_redrawn", {}).get("per_style", {})
print("unreachable draws", sum(len(v) for v in u.values()), "styles with any", len(u))
# Task 25: the rejection cause (unreachable_arm / arm_collision; Task 24 pools have none = unreachable_arm)
print("by cause", dict(Counter(x.get("cause", "unreachable_arm") for v in u.values() for x in v)))
for v in u.values():
    for x in v:
        if x.get("cause") == "arm_collision":
            f = x["failure"]
            print("  arm_collision seed", x["seed"], f["n_chain_feasible"], "reaching placements", f["collision_kinds"], f["reason"])
c = Counter()
for v in u.values():
    for x in v:
        f = x["failure"]
        c[(f["reason"].split()[0], tuple(f["limits_at_fail"]))] += 1
for k, v in c.most_common():
    print(" ", v, k)
print("by seed", dict(sorted(Counter(x["seed"] for v in u.values() for x in v).items())))
