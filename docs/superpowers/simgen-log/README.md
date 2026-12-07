# simgen task log (raw history)

Raw working log of the simgen implementation (27 Nov - 1 Dec 2026). Start with
[docs/simgen/DECISIONS.md](../../simgen/DECISIONS.md) and [docs/simgen/WORKSTREAMS.md](../../simgen/WORKSTREAMS.md);
come here for the evidence behind a decision or a number.

Each task of the plan (`docs/superpowers/plans/2026-11-27-grabette-simgen.md`) was implemented by an agent and
reviewed by another one; the human made the calls marked `USER` in the ledger.

| File | What it is |
|---|---|
| `progress.md` | The ledger: every task in order, commit ranges, results, rulings (`Ruling:`), user decisions (`USER`), deferred issues |
| `global-constraints.md` | Constraints every task had to respect |
| `task-N-brief.md` | Requirements of task N (written for the implementing agent) |
| `task-N-report.md` | Implementer report: what was done, measured numbers, concerns |
| `task-N-review*.md` | Review verdicts and findings, fix-round re-reviews |
| `task-10f-design.md` | Design note for the motion warping (Task 10f) |

Caveats:
- Paths like `/home/...`, `/tmp/...` and `sim_data/pilot_vNN` point to one machine; the datasets and figures are not
  in the repo.
- Briefs contain process rules for the agents (no pushes, Bash rules, GPU safety); the GPU safety rules also apply
  to people (see WORKSTREAMS.md).
- Review diffs are not copied: regenerate them from the commit ranges in `progress.md` with `git diff`.
- This is a snapshot; later work is logged in PRs and issues.
