# D1 review C1: bisection probes (arm search / arm replay reproducibility)

The question: are the arm results (search, start IK, arm replays) on the D1 heads less reproducible
than before D1?

These probes run on trees EXTRACTED from git, never on a shared worktree. A worktree being edited
by another agent changes what a spawned search process imports. Every package is imported from
the extracted tree via PYTHONPATH, in the parent process and in all children; each script asserts
this.

## Setup (once)
```bash
S=/tmp/d1_bisect                      # any scratch dir
mkdir -p $S/d1 $S/pre
git -C <grabette-policy> archive -o $S/d1.tar  811a492 libs robots
tar -xf $S/d1.tar  -C $S/d1
git -C <grabette-policy> archive -o $S/pre.tar 634e493 libs robots
tar -xf $S/pre.tar -C $S/pre
PY=<a grabette-policy workspace .venv>/bin/python     # its dependencies only; sources come from the tree
P=<this directory>
```
For the CPU budget, run at most 2 probes, or 4 evals_in_tree runs, at once, niced.

## Claims, commands, results observed on 2026-12-07

| # | claim | command | observed |
|---|---|---|---|
| 1 | Search process + start chains are insensitive to an extra env var of length 0-4097, on BOTH trees | `nice -n 10 $PY $P/probe.py $S/d1 0 1 2 3 5 8 13 37 64 300 1000 4097` (and `$S/pre`) | every pad: "searches differing from first: []; start chains differing: []" (d1 and pre) |
| 2 | ... and to the fd numbers in the child's argv (0-40 extra fds) | `nice -n 10 $PY $P/probe_fd.py $S/d1` (and `$S/pre`) | argv '20 23' .. '101 104': all [] (d1 and pre) |
| 3 | ... and to the search process's history (chain_at_base fresh vs after other queries) | `nice -n 10 $PY $P/probe_hist.py $S/d1` (and `$S/pre`) | max \|dq\| 0 on seeds 0, 5, 11, 55 (d1 and pre) |
| 4 | Pre-D1 code gives different arm results from another install path (process context) | `$PY $P/evals_in_tree.py $S/pre $S/ev_pre_a arm_t23`; then `python3 $P/deltas.py $S/ev_pre_a <model_update>/after` and `python3 $P/mag.py $S/ev_pre_a <model_update>/after arm_t23` | after/ = 634e493 run from the S1 worktree. t23 deltas equal on 12/20 seeds only; start margins differ on 20/20; track_pos max up to 35.7 mm; 1 reason differs |
| 5 | D1 vs pre-D1 in the SAME (extracted) context | `$PY $P/evals_in_tree.py $S/d1 $S/ev_d1_a arm_t23`; `python3 $P/deltas.py $S/ev_d1_a $S/ev_pre_a` | t23 deltas equal on 10/20 seeds: the D1 input change moves branch choices about as much as the context change in claim 4 |
| 6 | Neither tree is bit-reproducible run to run in a fixed context | run claim 4/5's evals twice (`ev_*_a`, `ev_*_b`), also under `setarch x86_64 -R` (no ASLR); `python3 $P/cmp3.py A B`; `python3 $P/mag.py A B arm_t23` | 0/20 JSONs identical, both trees, with and without ASLR. Deltas and start margins equal; metrics differ by <= 2e-4 mm / 2e-3 deg (t23). D1 arm_stored (`arm_stored arm_t23` runs): p50 up to 2.4 mm |
| 7 | The committed d1/arm_stored (12:48) is the outlier context | start margins of `<model_update>/d1`, the 14:11 re-run and `$S/ev_d1_a` | the 14:11 re-run == the clean extracted D1 tree on 20/20 start margins; so does a 2nd clean run (bit for bit); the committed d1/ differs on 20/20 (many by > 0.05 rad) |

## What this shows, and what it does not
- The reviewer's env-pad and process flips (task-D1-review.md C1) do not reproduce from clean trees, for D1 or for pre-D1 (claims 1-3).
- Arm results depend on the process context on pre-D1 as well (claim 4). This is the placo behaviour the arm_reach.py Task 24 comment documents (answers fixed when a Kinematics is built, depending on process state). It is pre-existing, not introduced by D1. The "634e493 re-run 60/60 identical" only repeated the same context.
- The mechanism inside placo is not identified here, nor is the source of the small run-to-run differences in claim 6.
- Consequence: the arm ceilings are not comparable episode by episode across contexts on ANY branch (S1 after/ vs d1/, or any two machines or paths). Compare success counts only.
- Generation: the arm_reachable / arm_collision_gate seed filter uses the same search, so it inherits the same context dependence (pre-existing). The generation bit-identity tests (test_simeval::test_generation_unchanged_vs_pilot, test_action_frame::test_default_bit_identical_to_v16) replay given seeds with the floating embodiment. They do not exercise the arm filter, and they ran in one context only (pytest in the S1 worktree).

## Follow-up (not D1)
Make the arm results reproducible:
- make placo's task ordering deterministic (upstream), or snap IK results / margins and break ties deterministically;
- give every IK process a fixed canonical context;
- then make test_arm_reach::test_search_order_independent strict again, and add a test that varies path / env.
