"""A generated dataset's keep / reject decisions and stored placements vs a reach_probe.py run over the same
seeds (Task 24 review round 1: does the fixed search change the dataset?).

  dataset_vs_probe.py DATASET PROBE.json
"""
import json
import sys
from pathlib import Path

sj = json.loads((Path(sys.argv[1]) / "meta" / "simgen.json").read_text())
probe = {int(k): v for k, v in json.load(open(sys.argv[2])).items()}
kept = dict(zip(sj["seeds"], sj["arm_placement"]))
tried = range(min(probe), max(sj["seeds"]) + 1)
rejected_now = [s for s in tried if not probe[s]["feasible"]]
lost = [s for s in kept if not probe[s]["feasible"]]                 # kept then, unreachable now
gained = [s for s in tried if s not in kept and probe[s]["feasible"]]  # rejected for any reason then
same_pl = sum(probe[s]["placement"] == kept[s]["placement"] and probe[s]["T_L_base"] == kept[s]["T_L_base"]
              for s in kept)
print(f"unreachable now: {rejected_now}; dataset failures {sj['failures']}")
print(f"kept episodes now unreachable: {lost}; dataset-missing seeds now reachable: {gained}")
print(f"stored placement identical on {same_pl}/{len(kept)} kept episodes")
