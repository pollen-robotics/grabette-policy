"""`simgen` command line."""
import json
import sys
from collections import Counter
from pathlib import Path

import click
import mujoco
import numpy as np

from .embodiments.openarm_placements import DEFAULT_PLACEMENT, PER_EPISODE, PLACEMENT_CHOICES, PLACEMENTS
from .frames import ACTION_FRAMES
from .pool import WORKERS_DEFAULT, limit_process

# Default `solve --min-rate` per embodiment (design doc 5.6).
MIN_RATE = {"floating": 0.9, "openarm": 0.7}
CHECK_SETTLE_S = 1.0          # check: free-object settle time
CHECK_VEL = 0.02              # check: max object speed (m/s) after the settle
CHECK_PENETRATION = 1e-3      # check: deepest allowed contact penetration at spawn (m)


def _rig_kw(grounding) -> dict:
    """Embodiment kwargs for the grounding's recording rig (none without a grounding:
    the embodiment's default rig)."""
    return {} if grounding is None else {"rig": grounding.rig}


@click.group()
def main():
    """Synthetic task/data generation from Grabette datasets."""
    limit_process()                     # every command: nice, few OpenCV threads (pool.py)


def _reach_detail(info: dict) -> str:
    """Why no OpenArm placement reaches an `unreachable_arm` draw, or why every reaching one of
    an `arm_collision` draw collides (arm_reach failure), else ''."""
    f = (info.get("arm_reach") or {}).get("failure")
    if not f:
        return ""
    if f.get("cause") == "arm_collision":
        return (f": {f['n_chain_feasible']} reaching placements, all colliding {f['collision_kinds']}; "
                f"first: step {f['fail_step']}/{f['n_steps']} ({f['reason']})")
    return (f": furthest at step {f['fail_step']}/{f['n_steps']} ({f['reason']}), "
            f"joints at IK limit {f['limits_at_fail'] or 'none'}")


def _spawn_problems(model, data, idx) -> list[str]:
    """Contacts at spawn: any interpenetration, or a task object touching anything but the table."""
    owner = {g: name for name, gs in idx.geoms.items() for g in gs}
    table = model.geom("simgen_tabletop").id
    out = []
    for c in data.contact[:data.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        n1, n2 = model.geom(g1).name or str(g1), model.geom(g2).name or str(g2)
        if c.dist < -CHECK_PENETRATION:
            out.append(f"penetration {-c.dist * 1e3:.1f} mm: {n1} / {n2}")
        elif (g1 in owner or g2 in owner) and table not in (g1, g2):
            out.append(f"spawn contact: {n1} / {n2}")
    return out


def _object_speed(model, data, body: int) -> float:
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, vel, 0)
    return float(np.linalg.norm(vel[3:]))


@main.command()
@click.argument("task", type=click.Path(exists=True, path_type=Path))
@click.option("--seeds", default=50, show_default=True, help="Number of random scenes.")
@click.option("--embodiment", default="floating", show_default=True)
def check(task: Path, seeds: int, embodiment: str):
    """Schema, compile, and a 1 s settle without spawn contacts over SEEDS scenes."""
    from .embodiments import get_embodiment
    from .randomize import sample_randomization
    from .runner import rig_mounts
    from .sampling import sample_scene
    from .scene import build_scene
    from .grounding import load_grounding
    from .spec import load_task

    spec = load_task(task)                      # schema errors raise here
    grounding = load_grounding(task, spec)
    emb = get_embodiment(embodiment, **_rig_kw(grounding))
    failures = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        scene = sample_scene(spec, grounding, rng)
        rand = sample_randomization(spec.environment.randomize, scene, spec, rng,
                                    rig_mounts(getattr(emb, "rig", None)),
                                    None if grounding is None else grounding.realism)
        model, idx = build_scene(spec, emb, scene, rand)
        sim = emb.make_sim(model, look=rand.look)
        emb.reset(sim, scene)                   # gripper at the start pose, mj_forward
        problems = _spawn_problems(model, sim.data, idx)
        for _ in range(round(CHECK_SETTLE_S / model.opt.timestep)):
            sim.step()
        mujoco.mj_forward(model, sim.data)
        for name, joint in idx.joint.items():
            if joint is None:
                continue                        # fixed object
            v = _object_speed(model, sim.data, idx.body[name])
            if v > CHECK_VEL:
                problems.append(f"'{name}' still moving after {CHECK_SETTLE_S} s: {v:.3f} m/s")
        failures += [(seed, p) for p in problems]
    for seed, p in failures:
        click.echo(f"seed {seed}: {p}")
    bad = len({s for s, _ in failures})
    click.echo(f"check {spec.name}: {seeds - bad}/{seeds} scenes OK -> {'FAIL' if bad else 'PASS'}")
    if bad:
        sys.exit(1)


@main.command()
@click.argument("task", type=click.Path(exists=True, path_type=Path))
@click.option("-n", "n", default=20, show_default=True, help="Number of successful episodes.")
@click.option("--embodiment", type=click.Choice(sorted(MIN_RATE)), default="floating",
              show_default=True)
@click.option("--out", "out", type=click.Path(path_type=Path), required=True,
              help="Output dataset root (must not exist).")
@click.option("--repo-id", default=None, help="LeRobot repo id [default: local/<task name>].")
@click.option("--seed0", default=0, show_default=True, help="First seed.")
@click.option("--workers", default=1, show_default=True,
              help=f"Parallel episode processes, 1..{WORKERS_DEFAULT} (pool.WORKERS_DEFAULT); "
                   "the dataset is the same as with 1.")
@click.option("--action-frame", "action_frame", type=click.Choice(ACTION_FRAMES), default="P",
              show_default=True,
              help="Frame of the written pose channels: P = the rig's pose frame; camera = the wrist "
                   "camera's optical frame (Task 28, frames.camera_rows_from_pose_rows).")
def generate(task: Path, n: int, embodiment: str, out: Path, repo_id: str | None,
             seed0: int, workers: int, action_frame: str):
    """Write N successful scripted episodes as a clean-schema LeRobot dataset.

    Seeds seed0, seed0+1, ... are tried until N succeed or 3N attempts were made;
    failed episodes are discarded (counted in meta/simgen.json). With --workers > 1 the
    episodes run in worker processes (one thread each, niced, own EGL context) a few seeds
    ahead and are written in seed order: same seeds, same episodes, same order.
    """
    from .embodiments import get_embodiment
    from .runner import episode_job, run_episode, run_seeds
    from .grounding import load_grounding
    from .spec import load_task
    from .writer import write_dataset

    if not 1 <= workers <= WORKERS_DEFAULT:
        raise click.UsageError(f"--workers must be in 1..{WORKERS_DEFAULT} (pool.WORKERS_DEFAULT)")
    spec = load_task(task)
    grounding = load_grounding(task, spec)
    emb = get_embodiment(embodiment, **_rig_kw(grounding))
    max_attempts = 3 * n
    failures: Counter = Counter()
    state = {"attempts": 0, "ok": 0}
    if workers == 1:                     # in this process, with the objects loaded above
        def job(a):
            return (a[2], *run_episode(spec, emb, a[2], grounding=grounding, render=True))
    else:
        job = episode_job

    def successes():
        seeds = ((task, embodiment, s) for s in range(seed0, seed0 + max_attempts))
        results = run_seeds(job, seeds, workers)
        try:
            for seed, rec, success, info in results:
                state["attempts"] += 1
                if not success:
                    failures[info["reason"]] += 1
                    click.echo(f"seed {seed}: failed ({info['reason']}){_reach_detail(info)}")
                    continue
                rec.meta["randomization"] = info["randomization"]   # sampled by run_episode
                state["ok"] += 1
                click.echo(f"seed {seed}: ok ({state['ok']}/{n})")
                yield rec
                if state["ok"] >= n:
                    return
        finally:
            results.close()              # stops the pool: seeds computed ahead are dropped

    if n < 1:
        raise click.UsageError("-n must be >= 1")
    records = successes()
    try:
        write_dataset(records, out, repo_id or f"local/{spec.name}", spec.language, spec,
                      embodiment, failures=failures, action_frame=action_frame)
    except ValueError:
        if state["ok"]:
            raise
        hist = "; ".join(f"{k}: {v}" for k, v in failures.most_common())
        raise click.ClickException(
            f"no successful episode in {state['attempts']} attempts, nothing written "
            f"(failures: {hist})")
    finally:
        # the writer may stop early (an error, Ctrl-C): stop the episode producer (the pool,
        # or the one-ahead thread of --workers 1) now, not at garbage collection
        records.close()
    click.echo(f"wrote {state['ok']}/{n} episodes in {state['attempts']} attempts -> {out}")
    if state["ok"] < n:
        click.echo(f"warning: only {state['ok']} successes within max_attempts={max_attempts}")
        sys.exit(1)


@main.command()
@click.argument("src", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("dst", type=click.Path(path_type=Path))
@click.option("--action-frame", "action_frame", type=click.Choice(["camera"]), required=True,
              help="Target frame of the pose channels (the source must be P).")
@click.option("--repo-id", default="local/reframed", show_default=True,
              help="LeRobot repo id DST is opened under for the stats pass (a local one needs no Hub).")
def reframe(src: Path, dst: Path, action_frame: str, repo_id: str):
    """Copy the simgen dataset SRC (P poses) to DST with its pose channels in another action
    frame (Task 28, writer.reframe_dataset): no regeneration, same episodes and videos."""
    from .writer import reframe_dataset
    rep = reframe_dataset(src, dst, action_frame, repo_id)
    click.echo(f"reframed {rep['episodes']} episodes / {rep['frames']} frames to {action_frame} "
               f"(max |change| {rep['max_abs_change']:.4f}) -> {dst}")


@main.command()
@click.argument("clean_root", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--raw-repo", required=True, help="Hub repo of the raw recordings (frame-0 depth).")
@click.option("--orig-root", type=click.Path(exists=True, file_okay=False, path_type=Path),
              required=True,
              help="Pre-cleaning dataset (original episode order == raw repo dirs), for the "
                   "clean -> raw episode mapping.")
@click.option("--out", "out", type=click.Path(path_type=Path), required=True,
              help="Output grounding.json.")
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Where *planes*.json caches are read / written [default: CLEAN_ROOT's parent].")
@click.option("--task", type=click.Path(exists=True, path_type=Path), default=None,
              help="Task (dir or task.yaml): its grounded object gets grasp_T_obj, and its "
                   "pose is localized in the wrist images if the object has a `detect:` block.")
@click.option("--workers", default=WORKERS_DEFAULT, show_default=True, help="Processes for the image localization.")
@click.option("--fps", type=float, default=None,
              help="True frame rate when the dataset's label is wrong (e.g. 28 for a pre-fix SLAM export "
                   "labelled 50): every seconds <-> frames conversion; video seeking keeps the label.")
def ground(clean_root: Path, raw_repo: str, orig_root: Path, out: Path, cache_dir: Path | None,
           task: Path | None, workers: int, fps: float | None):
    """Extract grounding.json from a clean-stage dataset; print a summary.

    Exits 1 if fewer than 80% of the episodes are kept.
    """
    from .grounding import MIN_KEPT, extract_grounding
    from .spec import load_task

    gr = extract_grounding(clean_root, raw_repo, cache_dir or clean_root.parent,
                           orig_root=orig_root, spec=None if task is None else load_task(task),
                           workers=workers, fps=fps)
    gr.to_json(out)
    click.echo(gr.summary())
    click.echo(f"-> {out}")
    if gr.kept_fraction < MIN_KEPT:
        click.echo(f"FAIL: kept fraction {gr.kept_fraction:.0%} < {MIN_KEPT:.0%}")
        sys.exit(1)


@main.command("style-pool")
@click.argument("task", type=click.Path(exists=True, path_type=Path))
@click.option("--seeds", default=5, show_default=True,
              help="Grounded scenes (seeds 0..SEEDS-1) each real style is tried on.")
@click.option("--min-success", default=None, type=int,
              help="Keep a style with at least this many successes [default: all SEEDS].")
@click.option("--embodiment", type=click.Choice(sorted(MIN_RATE)), default="floating",
              show_default=True)
@click.option("--workers", default=WORKERS_DEFAULT, show_default=True, help="Parallel processes.")
def style_pool(task: Path, seeds: int, min_success: int | None, embodiment: str, workers: int):
    """Sweep every real style of the task's grounding in sim; write style_pool.json
    (the styles sample_style may use) next to the grounding file."""
    from .style_pool import sweep, write_pool

    min_success = seeds if min_success is None else min_success
    rows = sweep(task, seeds, embodiment, workers)
    prov = write_pool(task, rows, min_success, embodiment)
    click.echo(f"kept {prov['kept']}/{prov['total']} styles "
               f"(low distal {prov['kept_low_distal']}/{prov['total_low_distal']})")


@main.group()
def realism():
    """The from_demos look (realism.py): assets built from the real demos."""


@realism.command("build")
@click.argument("task", type=click.Path(exists=True, path_type=Path))
@click.option("--extra-grounding", "extra", multiple=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Grounding file of another recording session (repeatable): one more asset set.")
@click.option("--stride", default=2, show_default=True, help="Every STRIDE-th kept episode builds the mosaic.")
@click.option("--preview-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Also write diagnostic images (fused cloth + table extent) here.")
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Keep / reuse the per-episode collections here (large; not assets).")
@click.option("--workers", default=WORKERS_DEFAULT, show_default=True, help="Processes for the per-episode mosaics.")
def realism_build(task: Path, extra: tuple, stride: int, preview_dir: Path | None, cache_dir: Path | None,
                  workers: int):
    """Build the look's asset sets (table texture + extent, room panorama, object colours,
    tone, lens vignette) of the task's grounding and EXTRA groundings, next to the task's
    grounding file (realism_build.py). Needs EGL."""
    from .realism_build import build
    index = build(task, extra, stride=stride, workers=workers, preview_dir=preview_dir, cache_dir=cache_dir,
                  log=click.echo)
    click.echo(f"sets {index['sets']}, {len(index['files'])} files")


@realism.command("room")
@click.argument("task", type=click.Path(exists=True, path_type=Path))
def realism_room(task: Path):
    """(Re)compute the room tone of the task's existing asset sets (look.json "room": skybox gain,
    dark-room share; realism_build.room), leaving the other assets as they are. Needs EGL."""
    from .realism_build import room
    room(task, log=click.echo)


@main.group()
def library():
    """The CC0 table / room library of the from_demos look (texture_library.py)."""


@library.command("fetch")
@click.option("--dir", "root", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Library directory [default: $SIMGEN_TEXTURE_LIBRARY, else "
                   "~/grabette-work/simgen_texture_library].")
def library_fetch(root: Path | None):
    """Download the manifest's tables and rooms (assets/texture_library.json) into the
    library directory; idempotent, every file checked against its sha256."""
    from .texture_library import fetch, library_dir, load_manifest
    root = library_dir() if root is None else root
    n = fetch(root, load_manifest(), log=click.echo)
    click.echo(f"{root}: {n['present']} present, {n['fetched']} fetched")


@main.command("tray-shape")
@click.argument("task", type=click.Path(exists=True, path_type=Path))
@click.argument("clean_root", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--episodes", default=40, show_default=True, help="Evenly spaced kept grounding episodes.")
@click.option("--out-json", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Write the fits (shapes, misfits, subsets) as JSON.")
def tray_shape(task: Path, clean_root: Path, episodes: int, out_json: Path | None):
    """Estimate the task tray's outer shape (rim L x W, base L x W, height) from the
    real wrist videos of CLEAN_ROOT, jointly over episodes (tray_shape.py); also per
    recording unit and per half of the episodes, with a held-out check."""
    import json

    from .tray_shape import estimate
    res = estimate(task, clean_root, episodes, log=click.echo)
    for name, f in res["fits"].items():
        s = np.asarray(f["shape_outer_m"]) * 1e3
        click.echo(f"{name:28s} rim {s[0]:6.1f} x {s[1]:6.1f}  base {s[2]:6.1f} x {s[3]:6.1f}  H {s[4]:5.1f} mm"
                   f"  ({f['n_views']} views, misfit p50 {f['misfit_p50']:.3f})")
    click.echo("subset range (mm): " + ", ".join(f"{v:.1f}" for v in res["subset_range_mm"]))
    if out_json is not None:
        out_json.write_text(json.dumps(res, indent=1) + "\n")
        click.echo(f"-> {out_json}")


@main.command("replay-real")
@click.argument("task", type=click.Path(exists=True, path_type=Path))
@click.argument("clean_root", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--episodes", default="20", show_default=True,
              help="K evenly spaced kept grounding episodes, or 'all'.")
@click.option("--min-rate", type=float, default=0.8, show_default=True,
              help="Exit 1 below this replay success rate.")
@click.option("--out-csv", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Per-episode diagnostics CSV.")
@click.option("--embodiment", type=click.Choice(["floating"]), default="floating", show_default=True)
@click.option("--workers", default=WORKERS_DEFAULT, show_default=True, help="Parallel processes.")
def replay_real(task: Path, clean_root: Path, episodes: str, min_rate: float, out_csv: Path | None,
                embodiment: str, workers: int):
    """Replay the real demos of CLEAN_ROOT (the task grounding's clean dataset) in
    their own grounded scenes; print the success rate, the failures and the
    gripper-table penetration diagnostics (see replay.py)."""
    from . import replay
    from .grounding import load_grounding
    from .spec import load_task

    spec = load_task(task)
    g = load_grounding(task, spec, pool=False)
    if g is None:
        raise click.UsageError(f"{task}: the spec has no grounding file")
    if episodes == "all":
        pos = list(range(len(g.episodes)))
    elif episodes.isdigit() and int(episodes) > 0:
        pos = replay.evenly_spaced(len(g.episodes), int(episodes))
    else:
        raise click.UsageError("--episodes: a positive integer or 'all'")
    ids = [g.episodes[i]["episode"] for i in pos]
    rows = replay.replay_many(task, clean_root, ids, embodiment, workers)
    if out_csv is not None:
        replay.write_csv(rows, out_csv)
    click.echo(f"{spec.name} [{embodiment}] replay of {len(rows)} real episodes")
    click.echo(replay.summary(rows))
    if out_csv is not None:
        click.echo(f"-> {out_csv}")
    rate = sum(r["success"] for r in rows) / len(rows)
    if rate < min_rate:
        click.echo(f"FAIL: replay rate {rate:.0%} < {min_rate:.0%}")
        sys.exit(1)


@main.command("replay-bimanual")
@click.argument("fused_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--episodes", default="lenient", show_default=True,
              help="Comma-separated episode indices, or 'lenient' (the spec's lenient set from index.json).")
@click.option("--out", "out", type=click.Path(file_okay=False, path_type=Path), required=True,
              help="Output directory: episode_XXXXXX.json (+ its scene / video dir) and summary.json.")
@click.option("--anchor-right-on-cap", is_flag=True, help="Replay the right path relative to the cap.")
@click.option("--fingers-open", is_flag=True, help="Control: the right fingers open from the approach on.")
@click.option("--video", default=0, show_default=True, help="Render N evenly spaced episodes (serially).")
@click.option("--params", "params_json", default="{}", show_default=True,
              help="Contact parameters over replay_bimanual.DEFAULT_PARAMS (= the fitted set, "
                   "scripts/bottle_m1/params_fitted.json): JSON, or @FILE of JSON (cap_frictionloss, "
                   "cap_damping, pad_friction, squeeze_rad).")
@click.option("--min-ratio", type=float, default=None,
              help="Success: cap turn >= this x the demo turn [default: replay_bimanual.SUCCESS_RATIO].")
@click.option("--workers", default=WORKERS_DEFAULT, show_default=True, help="Parallel processes.")
def replay_bimanual_cmd(fused_dir: Path, episodes: str, out: Path, anchor_right_on_cap: bool, fingers_open: bool,
                        video: int, params_json: str, min_ratio: float | None, workers: int):
    """Open-loop two-hand replay of the fused bottle demos of FUSED_DIR in their own bottle + cap
    scenes (replay_bimanual.py); print the counts and one line per episode."""
    from . import replay_bimanual as rb
    from .replay import evenly_spaced
    if not 1 <= workers <= WORKERS_DEFAULT:
        raise click.UsageError(f"--workers must be in 1..{WORKERS_DEFAULT} (pool.WORKERS_DEFAULT)")
    if episodes == "lenient":
        eps = rb.lenient_episodes(fused_dir)
    else:
        try:
            eps = [int(x) for x in episodes.split(",") if x.strip()]
        except ValueError:
            raise click.UsageError("--episodes: comma-separated integers or 'lenient'") from None
    vids = [eps[i] for i in evenly_spaced(len(eps), video)] if video > 0 else []
    try:
        params = json.loads(Path(params_json[1:]).read_text() if params_json.startswith("@") else params_json)
    except (OSError, json.JSONDecodeError) as e:
        raise click.UsageError(f"--params: {e}") from None
    if not isinstance(params, dict):
        raise click.UsageError("--params: a JSON object expected")
    kw = {"anchor_right_on_cap": anchor_right_on_cap, "fingers_open": fingers_open, "params": params}
    if min_ratio is not None:
        kw["min_ratio"] = min_ratio
    rows = rb.replay_many(fused_dir, eps, out, workers=workers, video_episodes=vids, **kw)
    s = rb.summary(rows)
    click.echo(f"replay-bimanual ({'anchored' if anchor_right_on_cap else 'as recorded'}"
               f"{', fingers open' if fingers_open else ''}): {s['success']}/{s['replayed']} replayed succeed "
               f"({s['success_no_overrun']} without cap_overrun {s['cap_overrun']}; 90 deg: {s['success_90']}); "
               f"{len(s['rejected'])} rejected of {s['n']}")
    for r in rows:
        if r.get("max_cap_deg") is None:
            click.echo(f"  ep {r['episode']}: {'rejected' if r.get('rejected') else 'failed'}: {r['reason']}")
        else:
            click.echo(f"  ep {r['episode']}: {'OK ' if r['success'] else 'no '} cap {r['twist_end_cap_deg']:.0f} / demo "
                       f"{r['demo_rel_turn_deg']:.0f} deg, tilt {r['bottle_tilt_deg']:.1f} deg, slide "
                       f"{r['bottle_slide_mm']:.1f} mm{'' if r['success'] else '  (' + r['reason'] + ')'}")
    click.echo(f"-> {out / 'summary.json'}")


@main.command("track-lead")
@click.argument("task", type=click.Path(exists=True, path_type=Path))
@click.argument("clean_root", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--episodes", default=20, show_default=True, help="Evenly spaced kept episodes.")
def track_lead(task: Path, clean_root: Path, episodes: int):
    """Measure the floating embodiment's "track" actuator lag on free fingers from the
    real finger traces of CLEAN_ROOT (replay.measure_track_lead); compare with
    embodiments/floating.py TRACK_LEAD_S."""
    from . import replay
    from .embodiments import get_embodiment
    from .grounding import load_grounding
    from .spec import load_task

    spec = load_task(task)
    g = load_grounding(task, spec, pool=False)
    if g is None:
        raise click.UsageError(f"{task}: the spec has no grounding file")
    emb = get_embodiment("floating", rig=g.rig)
    res = replay.measure_track_lead(spec, g, clean_root, emb, n=episodes)
    for s, r in zip(res["shifts_s"], res["rms"]):
        click.echo(f"shift {s * 1e3:6.1f} ms  rms {r:.4f} rad")
    click.echo(f"lead {res['lead_s'] * 1e3:.1f} ms (per joint "
               f"{', '.join(f'{x * 1e3:.1f}' for x in res['lead_per_joint_s'])} ms); "
               f"TRACK_LEAD_S = {emb.track_lead_s * 1e3:.1f} ms")


@main.command()
@click.argument("task", type=click.Path(exists=True, path_type=Path))
@click.option("-n", "n", default=20, show_default=True, help="Number of episodes.")
@click.option("--embodiment", type=click.Choice(sorted(MIN_RATE)), default="floating",
              show_default=True)
@click.option("--seed0", default=0, show_default=True, help="First seed (seeds seed0..seed0+n-1).")
@click.option("--min-rate", type=float, default=None,
              help="Exit 1 below this success rate [default: 0.9 floating, 0.7 openarm].")
def solve(task: Path, n: int, embodiment: str, seed0: int, min_rate: float | None):
    """Run the scripted solver on N randomized scenes; print the success rate.

    With the task's arm_reachable filter, a draw no OpenArm placement reaches is rejected
    and the next seed drawn, as generation does (listed, not counted; at most 3N draws)."""
    from .embodiments import get_embodiment
    from .runner import ARM_REJECTS, run_episode
    from .grounding import load_grounding
    from .spec import load_task

    spec = load_task(task)
    grounding = load_grounding(task, spec)
    emb = get_embodiment(embodiment, **_rig_kw(grounding))
    min_rate = MIN_RATE[embodiment] if min_rate is None else min_rate
    ok, done, reasons, rejected, rej_causes = 0, 0, Counter(), [], Counter()
    for seed in range(seed0, seed0 + 3 * n):
        if done >= n:
            break
        _, success, info = run_episode(spec, emb, seed, grounding=grounding, render=False)
        if info["reason"] in ARM_REJECTS:
            rejected.append(seed)
            rej_causes[info["reason"]] += 1
            click.echo(f"seed {seed}: rejected ({info['reason']}){_reach_detail(info)}")
            continue
        done += 1
        ok += success
        if not success:
            reasons[info["reason"]] += 1
            click.echo(f"seed {seed}: {info['reason']}")
    if rejected:
        click.echo(f"rejected draws ({dict(rej_causes)}, redrawn): {len(rejected)} {rejected}")
    if done < n:                         # the redraws ran out: the rate would be over fewer episodes
        click.echo(f"FAIL: only {done}/{n} episodes evaluated within {3 * n} draws "
                   f"({len(rejected)} rejected as {' / '.join(ARM_REJECTS)})")
        sys.exit(1)
    rate = ok / n
    click.echo(f"{spec.name} [{embodiment}] success rate: {ok}/{n} = {rate:.0%} (min {min_rate:.0%})")
    for reason, count in reasons.most_common():
        click.echo(f"  {count:4d}  {reason}")
    if rate < min_rate:
        sys.exit(1)


@main.command("eval")
@click.argument("task", type=click.Path(exists=True, path_type=Path))
@click.option("--checkpoint", default=None,
              help="Policy to evaluate: a LeRobot checkpoint dir (pretrained_model) or a Hub repo id.")
@click.option("--replay", "replay_root", type=click.Path(exists=True, file_okay=False, path_type=Path),
              default=None,
              help="Instead of a policy: replay this simgen dataset's (or conversion's) recorded "
                   "actions open loop from its own seeds (validates the eval env).")
@click.option("--episodes", default=50, show_default=True,
              help="Episodes (policy: seeds seed0.., replay: evenly spaced dataset episodes).")
@click.option("--seed0", default=None, type=int,
              help="First eval seed [default: simeval.EVAL_SEED0 = 100000, held out from training].")
@click.option("--video", default=0, show_default=True,
              help="Write mp4s (wrist | third person) of the first K episodes.")
@click.option("--out", "out", type=click.Path(path_type=Path), required=True,
              help="Output dir: summary.json, episodes/*.json, videos/*.mp4.")
@click.option("--device", default=None, help="Policy torch device [default: cuda if available].")
@click.option("--timeout", "timeout_s", default=None, type=float,
              help="Policy episode limit, s of sim time [default: simeval.TIMEOUT_S].")
@click.option("--ceiling", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
              help="summary.json of a --replay run of the policy's training data: its rate (the "
                   "env's ceiling for that data) is stored and printed next to the policy's.")
@click.option("--embodiment", type=click.Choice(["floating", "openarm"]), default="floating",
              show_default=True,
              help="floating: the Grabette on a mocap weld; openarm: the OpenArm + Gripette driven "
                   "through the real robot's control path (simeval_openarm.py).")
@click.option("--control-frame", "control_frame", type=click.Choice(["control", "oak_l", "pose"]),
              default="control", show_default=True,
              help="openarm only: the frame the pose deltas drive: control = the real stack's "
                   "CONTROL_FRAME, which is the dataset pose frame P since #42. oak_l / pose: "
                   "deprecated aliases of control (the pre-#42 values; same frame now).")
@click.option("--placement", type=click.Choice(list(PLACEMENT_CHOICES)), default=None,
              help=f"openarm only: the robot placement (embodiments/openarm_placements.py) "
                   f"[default: {DEFAULT_PLACEMENT}]. per_episode = per seed, where its planned episode is "
                   f"reachable with the driver limits (arm_reach.py; with the task's arm_collision_gate "
                   f"also collision-free; seeds no placement reaches are "
                   f"excluded); nominal ones, one for every seed: t23 = Task 23's driver-limit-aware "
                   f"re-search (table 0.42 m below the shoulder); t23_table034 = the same with the table "
                   f"kept at 0.34 m; t19 = the previous one (plan Task 12 setup).")
@click.option("--action-frame", "action_frame", type=click.Choice(ACTION_FRAMES), default=None,
              help="Frame of the agent's pose actions (Task 28) [default: the training / replayed "
                   "dataset's meta/simgen.json action_frame]. Refused when it differs from the dataset's; "
                   "required when the dataset's frame cannot be read (the eval fails closed).")
@click.option("--interp-mode", "interp_mode", type=click.Choice(["exp", "ff2"]), default="exp", show_default=True,
              help="openarm only: the server's joint setpoint interpolator (gripette_core.arm_service): exp = "
                   "grpc_server_real's default alpha filter; ff2 = 2nd-order with velocity feedforward (no lag).")
def eval_cmd(task: Path, checkpoint: str | None, replay_root: Path | None, episodes: int,
             seed0: int | None, video: int, out: Path, device: str | None, timeout_s: float | None,
             ceiling: Path | None, embodiment: str, control_frame: str, placement: str,
             action_frame: str | None, interp_mode: str):
    """Closed-loop evaluation of a policy in TASK's generated scenes (simeval.py): success
    rate with a 95 % interval, failure reasons, mean episode time, per-episode JSON and
    sample videos."""
    from . import simeval
    from .embodiments import get_embodiment
    from .grounding import load_grounding
    from .replay import evenly_spaced
    from .spec import load_task

    if (checkpoint is None) == (replay_root is None):
        raise click.UsageError("give exactly one of --checkpoint / --replay")
    if placement is not None and embodiment != "openarm":
        click.echo(f"note: --placement is ignored with --embodiment {embodiment}")
    placement = placement or DEFAULT_PLACEMENT
    spec = load_task(task)
    grounding = load_grounding(task, spec)
    emb = get_embodiment(embodiment, **_rig_kw(grounding),
                         **({"placement": placement} if embodiment == "openarm" else {}))
    if embodiment == "openarm":
        from .simeval_openarm import DEPRECATED_CONTROL_FRAMES, OpenArmEvalEnv, recorded_placements, resolve_control_frame
        if control_frame in DEPRECATED_CONTROL_FRAMES:
            click.echo(f"warning: --control-frame {control_frame} is deprecated "
                       f"({DEPRECATED_CONTROL_FRAMES[control_frame]}): using control")
        control_frame = resolve_control_frame(control_frame, warn=False)   # warned just above
        stored = {}
        if replay_root is not None and placement == PER_EPISODE:
            # the generation's per-episode placements (spec arm_reachable), reused as recorded
            stored = recorded_placements(replay_root)
            click.echo(f"per_episode placement: {len(stored)} recorded in the dataset, the other seeds searched")

        def make_env(*args, **kw):
            return OpenArmEvalEnv(*args, control_frame=control_frame, stored_placements=stored,
                                  interp_mode=interp_mode, **kw)
    else:
        make_env = simeval.SimEvalEnv
    extra = {}
    if ceiling is not None:
        c = json.loads(ceiling.read_text())
        extra["replay_ceiling"] = {k: c.get(k) for k in ("success_rate", "ci95", "episodes",
                                                         "replay_dataset", "clean_success_rate",
                                                         "clean_ci95")}
        extra["replay_ceiling"]["summary"] = str(ceiling.resolve())
    if replay_root is not None:
        if seed0 is not None or timeout_s is not None:
            click.echo("note: --seed0 / --timeout are ignored with --replay (the dataset's seeds "
                       "and record lengths are used)")
        extra["replay_dataset"] = str(replay_root.resolve())
        contract = simeval.dataset_contract(replay_root, action_frame)
        seeds_all, acts = simeval.dataset_episodes(replay_root)
        sel = evenly_spaced(len(seeds_all), episodes)
        seeds = [seeds_all[i] for i in sel]
        agent = simeval.ReplayAgent({seeds_all[i]: acts[i] for i in sel})
        lens = {seeds_all[i]: len(acts[i]) for i in sel}
        # the record, then a hold for the settle the trimmed record no longer contains
        timeout = (lambda s: (lens[s] - 1) / simeval.FPS + simeval.REPLAY_HOLD_S)
        env = make_env(spec, emb, grounding, contract, render=video > 0, start="record")
    else:
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(WORKERS_DEFAULT)          # leave the user cores (pool.py)
        agent = simeval.PolicyAgent.from_checkpoint(checkpoint, device, spec.language, action_frame)
        contract = agent.contract
        s0 = simeval.EVAL_SEED0 if seed0 is None else seed0
        seeds = list(range(s0, s0 + episodes))
        if s0 < simeval.EVAL_SEED0:
            click.echo(f"warning: seeds {s0}..{s0 + episodes - 1} are below the held-out block "
                       f"(>= {simeval.EVAL_SEED0}); generation/training seeds start at 0")
        timeout = simeval.TIMEOUT_S if timeout_s is None else timeout_s
        env = make_env(spec, emb, grounding, contract)
    click.echo(f"embodiment: {embodiment}" + (f" (control frame {control_frame}, placement {placement} "
                                              f"{PLACEMENTS.get(placement, '(searched per seed)')})"
                                              if embodiment == "openarm" else ""))
    click.echo(f"contract: image {contract.image_hw}, gripper "
               f"{'(strategy, closure)' if contract.projection is not None else 'raw angles'}, "
               f"{'chunk-relative' if contract.chunk_relative else 'absolute'} poses, "
               f"action frame {contract.action_frame}")
    extra["action_frame"] = contract.action_frame
    extra["action_frame_requested"] = action_frame          # None: read from the dataset meta
    s = simeval.evaluate(env, agent, seeds, out, n_video=video, timeout_s=timeout, log=click.echo,
                         extra=extra)
    lo, hi = s["ci95"]
    clo, chi = s["clean_ci95"]
    click.echo(f"{spec.name}: task success {s['successes']}/{s['episodes']} = {s['success_rate']:.1%} "
               f"(95 % CI {lo:.1%}-{hi:.1%}), mean episode {s['mean_time_s']:.1f} s")
    click.echo(f"  task success with no table contact > 1 mm: {s['clean_successes']}/{s['episodes']} = "
               f"{s['clean_success_rate']:.1%} (95 % CI {clo:.1%}-{chi:.1%})")
    if s["table_contact_episodes"]:
        click.echo(f"  table contact > 1 mm in {s['table_contact_episodes']}/{s['episodes']} episodes "
                   f"({s['table_contact_share']:.0%}; {s['table_contact_successes']} of them succeed), "
                   f"depth p50 {s['table_contact_depth_mm_p50']:.2f} mm, max {s['table_contact_depth_mm_max']:.2f} mm")
    if "replay_ceiling" in s:
        c = s["replay_ceiling"]
        click.echo(f"  replay ceiling (the env on {c['replay_dataset'] or c['summary']}): {c['success_rate']:.1%} "
                   f"(95 % CI {c['ci95'][0]:.1%}-{c['ci95'][1]:.1%}, {c['episodes']} episodes)"
                   + (f"; no table contact: {c['clean_success_rate']:.1%}"
                      if c.get("clean_success_rate") is not None else ""))
    elif checkpoint is not None:
        click.echo("  no --ceiling given: read this rate against the env's replay ceiling of the "
                   "training data (simgen eval --replay --out DIR, then --ceiling DIR/summary.json)")
    for reason, count in sorted(s["failure_reasons"].items(), key=lambda kv: -kv[1]):
        click.echo(f"  {count:4d}  {reason}")
    if s["invalid_start_seeds"]:
        click.echo(f"  not counted (start already penetrating the table; generation would count them "
                   f"as table_penetration): {s['invalid_start_seeds']}")
    if s["infeasible_start_seeds"]:
        click.echo(f"  not counted (no arm placement reaches the start): {s['infeasible_start_seeds']}")
    if s.get("unreachable_arm_seeds"):
        click.echo(f"  not counted (no arm placement reaches the planned episode): {s['unreachable_arm_seeds']}")
    if "arm" in s:
        a = s["arm"]
        click.echo(f"  arm: placement corrected on {len(a['corrected_seeds'])}/{a['placed_seeds']} seeds; "
                   f"failures {a['failure_class']}; flags on failed episodes {a['flags_failed_episodes']}, "
                   f"on all {a['flags_all_episodes']}")
    click.echo(f"-> {out}")
