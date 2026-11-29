"""Style-pool sweep: which real demo styles succeed in sim (`simgen style-pool`).

Some real styles fail in sim (e.g. flatter grasps the all-geometry table
clearance lifts above the cube). The sweep runs each grounding episode's style
(no jitter) on the grounded scenes of seeds 0..seeds-1 and keeps the episodes
with at least `min_success` successes. The result, `style_pool.json` next to
the grounding file, is loaded by `grounding.load_grounding`, which checks its
recorded grounding sha256 (error) and spec hash (warning).
"""
import datetime
import json
from pathlib import Path

from .grounding import STYLE_POOL, Grounding, file_sha256, grounding_path
from .sampling import episode_style

LOW_DISTAL = 0.3        # rad, real: below = the low-distal grasp mode


def _sweep_one(args) -> dict:
    """(task dir, embodiment, grounding position, seeds) -> per-run results of that style."""
    from .embodiments import get_embodiment
    from .grounding import load_grounding
    from .runner import run_episode
    from .spec import load_task
    task, embodiment, i, seeds = args
    spec = load_task(task)
    g = load_grounding(task, spec, pool=False)
    e = g.episodes[i]
    emb = get_embodiment(embodiment, rig=g.rig)        # the grounding's recording rig
    style = episode_style(e)
    runs = []
    for seed in seeds:
        _, ok, info = run_episode(spec, emb, seed, grounding=g, render=False, style=style)
        runs.append({"seed": seed, "ok": bool(ok), "reason": info["reason"],
                     "max_table_penetration_mm": round(info["max_table_penetration"] * 1e3, 3)})
    return {"episode": e["episode"], "grasp_q_real": e["grasp_q_real"], "runs": runs}


def sweep(task: Path, seeds: int, embodiment: str = "floating", workers: int = 1) -> list[dict]:
    """Per grounding episode: its style's runs on seeds 0..seeds-1."""
    from .spec import load_task
    g = Grounding.from_json(grounding_path(task, load_task(task)))
    jobs = [(Path(task), embodiment, i, list(range(seeds))) for i in range(len(g.episodes))]
    if workers <= 1:
        from .pool import limit_process
        limit_process(1)                       # serial: same caps as a worker
        return [_sweep_one(j) for j in jobs]
    from .pool import single_thread_pool
    with single_thread_pool(workers) as pool:
        return pool.map(_sweep_one, jobs, chunksize=1)


def write_pool(task: Path, rows: list[dict], min_success: int, embodiment: str) -> dict:
    """Write STYLE_POOL next to the grounding; returns its provenance."""
    from .spec import load_task
    spec = load_task(task)
    gpath = grounding_path(task, spec)
    seeds = [r["seed"] for r in rows[0]["runs"]]
    n_ok = {r["episode"]: sum(x["ok"] for x in r["runs"]) for r in rows}
    keep = [ep for ep, k in n_ok.items() if k >= min_success]
    low = {r["episode"] for r in rows if r["grasp_q_real"][1] < LOW_DISTAL}
    prov = {
        "what": "grounding episodes (`episode` ids) whose skill style sampling.sample_style uses",
        "command": f"simgen style-pool {Path(task).name} --seeds {len(seeds)} "
                   f"--min-success {min_success} --embodiment {embodiment}",
        "criterion": f"the episode's style (no jitter) succeeds on >= {min_success} of the "
                     f"grounded scenes of seeds {seeds[0]}-{seeds[-1]} ({embodiment})",
        "date": datetime.date.today().isoformat(),
        "grounding_sha256": file_sha256(gpath),
        "spec_hash": spec.spec_hash(),
        "kept": len(keep), "total": len(rows),
        "kept_low_distal": sum(e in low for e in keep), "total_low_distal": len(low),
        "per_style_ok": {str(ep): f"{k}/{len(seeds)}" for ep, k in n_ok.items()},
    }
    (gpath.parent / STYLE_POOL).write_text(
        json.dumps({"provenance": prov, "episodes": keep}, indent=1) + "\n")
    return prov
