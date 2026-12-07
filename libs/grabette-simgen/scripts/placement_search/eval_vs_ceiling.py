"""eval_vs_ceiling.py RAW REPLAY_RUN POLICY_RUN [POLICY_RUN...] (Task 27): a policy eval read against the replay
ceiling on the SAME seeds.

RAW = `simgen generate --seed0 S0` on the eval seeds (the scripted expert; failed draws are skipped and
listed in meta/simgen.json), REPLAY_RUN = `simgen eval --embodiment openarm --replay <RAW graspproj>`,
POLICY_RUN = `simgen eval --embodiment openarm --checkpoint ...` from the same S0.

On the policy run's seeds: ceiling success = the expert succeeded in generation AND its recorded actions
succeed when replayed on the arm (a generation failure counts as a ceiling failure: no demo exists for it);
seeds no placement reaches (unreachable_arm) are excluded from both. Also prints the 2x2 policy/ceiling
table and whether the policy run's searched placement equals the generation's stored one (search
determinism across processes / machines)."""
import json
import sys
from pathlib import Path


def episodes(run):
    return {e["seed"]: e for e in (json.loads(p.read_text()) for p in sorted((Path(run) / "episodes").glob("*.json")))}


raw, rep = Path(sys.argv[1]), episodes(sys.argv[2])
meta = json.loads((raw / "meta" / "simgen.json").read_text())
stored = dict(zip(meta["seeds"], meta["arm_placement"]))
EXCL = ("start_penetration", "start_infeasible", "unreachable_arm")
for run in sys.argv[3:]:
    pol = episodes(run)
    seeds = sorted(pol)
    valid = [s for s in seeds if pol[s]["reason"] not in EXCL]
    gen_fail = [s for s in valid if s not in stored]
    ceil = {s: s in stored and s in rep and rep[s]["success"] for s in valid}
    ceil_clean = {s: ceil[s] and rep[s]["table_contact"]["frames"] == 0 for s in valid}
    rep_fail = [s for s in valid if s in stored and not ceil[s]]
    ok = {s: pol[s]["success"] for s in valid}
    both = sum(ok[s] and ceil[s] for s in valid)
    only_pol = [s for s in valid if ok[s] and not ceil[s]]
    only_ceil = [s for s in valid if ceil[s] and not ok[s]]
    same_pl = sum(1 for s in valid if s in stored
                  and pol[s]["arm"]["placement"]["per_episode"]["placement"] == stored[s]["placement"])
    n_st = sum(1 for s in valid if s in stored)
    print(f"{Path(run).name}: {len(valid)} valid seeds (excluded {[s for s in seeds if s not in valid]})")
    print(f"  policy task {sum(ok.values())}/{len(valid)}; ceiling task {sum(ceil.values())}/{len(valid)}, "
          f"clean {sum(ceil_clean.values())}/{len(valid)}")
    print(f"  ceiling failures: generation (expert) {gen_fail}; replay on arm {rep_fail} "
          f"{[rep[s]['reason'] for s in rep_fail]}")
    print(f"  both succeed {both}; policy only {only_pol}; ceiling only {len(only_ceil)}; "
          f"neither {len(valid) - both - len(only_pol) - len(only_ceil)}")
    print(f"  policy success on ceiling-success seeds: {both}/{sum(ceil.values())}")
    print(f"  placement = generation's stored placement on {same_pl}/{n_st} seeds")
    # where the searched placement differs (another machine's IK solver can take another branch, Task 24):
    # the policy's and ceiling's results on the two groups, and how far the placements are apart
    diff = [s for s in valid if s in stored
            and pol[s]["arm"]["placement"]["per_episode"]["placement"] != stored[s]["placement"]]
    if diff:
        same = [s for s in valid if s in stored and s not in diff]
        for name, grp in (("same placement", same), ("different placement", diff)):
            print(f"  {name}: {len(grp)} seeds, policy {sum(ok[s] for s in grp)}, ceiling {sum(ceil[s] for s in grp)}")
        d = [{k: round(pol[s]["arm"]["placement"]["per_episode"]["placement"][k] - stored[s]["placement"][k], 4)
              for k in stored[s]["placement"]} for s in diff]
        for k in d[0]:
            v = sorted(abs(x[k]) for x in d)
            print(f"  |delta {k}| over the {len(d)} different: changed on {sum(x > 0 for x in v)}, "
                  f"median {v[len(v) // 2]}, max {v[-1]}")
