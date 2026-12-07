"""replay_breakdown.py RUN_DIR [RUN_DIR...] (`simgen eval --embodiment openarm` outputs): task success, clean success and a failure breakdown per arm replay run.

Failure class (first match): unreachable = server reject / integrator > 10 mm or 5 deg off the command /
IK-jump freeze (the pose is out of the driver-limited workspace); joint_limit = a driver clip (joint
limit or 8 deg step) without the above; arm_table_contact = an arm (non-gripper) link touched the
table / objects, or a guarded link entered the pedestal column, without the above; physics = none of
these (grasp, dynamics: lag / sag, gripper-table contact)."""
import collections
import json
import sys
from pathlib import Path

for run in sys.argv[1:]:
    run = Path(run)
    s = json.loads((run / "summary.json").read_text())
    eps = [json.loads(p.read_text()) for p in sorted((run / "episodes").glob("*.json"))]
    valid = [e for e in eps if e["reason"] not in ("start_penetration", "start_infeasible", "unreachable_arm")]
    fail = collections.Counter()
    reasons = collections.Counter()
    for e in valid:
        if e["success"]:
            continue
        f = set(e["arm"]["flags"])
        k = ("arm_collision" if "arm_collision" in f else
             "unreachable" if f & {"frozen", "rejected", "unreachable"} else
             "joint_limit" if "driver_clip" in f else
             "arm_table_contact" if f & {"arm_contact", "pedestal"} else "physics")
        fail[k] += 1
        reasons[e["reason"].split(":")[0] + ":" + (e["reason"].split(":")[1] if ":" in e["reason"] else "")] += 1
    contact = sum(1 for e in valid if e["table_contact"]["frames"] > 0)
    print(f"{run.name}: task {s['successes']}/{s['episodes']}, clean {s['clean_successes']}/{s['episodes']}, "
          f"invalid {len(eps) - len(valid)} {s.get('infeasible_start_seeds', [])} "
          f"unreachable_arm {s.get('unreachable_arm_seeds', [])}, gripper-table contact eps {contact}, "
          f"corrected {len(s['arm']['corrected_seeds'])}")
    print("   failures:", dict(fail), " reasons:", dict(reasons))
    print("   flags on all:", s["arm"]["flags_all_episodes"])
    if any("gate" in e["arm"] for e in valid):          # Task 25: the collision gate on the measured joints
        gv = [e for e in valid if e["arm"]["gate"]["violation_frames"]]
        gate_clean = sum(1 for e in valid if e["success"] and not e["arm"]["gate"]["violation_frames"])
        kinds = collections.Counter(k for e in gv for k in e["arm"]["gate"]["violation_frames"])
        pairs = collections.Counter(tuple(e["arm"]["gate"]["min_gap_pair"]) for e in gv)
        print(f"   gate (margin {valid[0]['arm']['gate']['margin_mm']:.0f} mm): violations in {len(gv)} eps "
              f"{sorted(e['seed'] for e in gv)}, by kind {dict(kinds)}, closest pairs {dict(pairs)}; "
              f"task success without a violation {gate_clean}/{len(valid)}; arm_collision "
              f"{[e['seed'] for e in valid if e['reason'] == 'arm_collision']}")
