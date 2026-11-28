import csv
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

import grabette_simgen
from grabette_simgen.cli import main
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.grounding import extract_grounding, load_grounding
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
CLEAN = Path("/home/steve/grabette-work/put_red_cube_green_box/pipeline/clean")


def test_evenly_spaced():
    from grabette_simgen.replay import evenly_spaced
    assert evenly_spaced(163, 20)[0] == 0 and evenly_spaced(163, 20)[-1] == 162
    assert len(evenly_spaced(163, 20)) == 20
    assert evenly_spaced(5, 20) == [0, 1, 2, 3, 4]


@pytest.fixture(scope="module")
def roundtrip(tmp_path_factory):
    """Scripted sim episode (seed 0) -> clean dataset -> grounding with the known sim
    table plane (no raw repo, no orig dataset: `planes` given, so no clean -> raw
    mapping is needed). Returns (spec, emb, rec, info, grounding, dataset root)."""
    from grabette_simgen.runner import run_episode
    from grabette_simgen.writer import write_dataset

    from grabette_simgen.frames import pose_from_root

    tmp = tmp_path_factory.mktemp("roundtrip")
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec)
    rig = g.rig                     # written and regrounded with the same pose-origin correction
    emb = get_embodiment("floating", rig=rig)
    rec, ok, info = run_episode(spec, emb, 0, grounding=g, render=True)
    assert ok
    ds = write_dataset([rec], tmp / "ds", "local/replay_test", spec.language, spec, "floating")
    # the sim table plane in the frame-0 POSE frame (depth camera): L's z axis, h0 above it
    P0 = pose_from_root(rec.T_L_root[0], rig.pose_origin_offset_m, rig.pose_origin_rotvec_deg)
    planes = {0: (P0[:3, :3].T @ np.array([0.0, 0.0, 1.0]), float(P0[2, 3]))}
    gr = extract_grounding(ds, None, tmp, planes=planes, rig=rig)
    assert len(gr.episodes) == 1, gr.excluded
    return spec, emb, rec, info, gr, ds


def test_replay_roundtrip_reanchoring(roundtrip):
    """The re-anchored clean path comes back as the sim path, in the same L up to a
    horizontal shift: the regrounded L has its origin below the written pose frame at
    frame 0, the sim's L below the source real episode's pose frame (they differ by
    how closely the sim tracks the start pose). Both have x along the pose frame's
    start heading; written and regrounded with the grounding rig's correction."""
    from grabette_simgen.frames import fingertip_point_in_root, pose_from_root
    from grabette_simgen.grounding import _read_clean, root_poses_L
    spec, emb, rec, info, gr, ds = roundtrip
    e = gr.episodes[0]
    c = (gr.rig.pose_origin_offset_m, gr.rig.pose_origin_rotvec_deg)
    actions, _, _ = _read_clean(ds)
    T_L = root_poses_L(actions[0], np.asarray(e["start_T_L"]), *c)
    shift = np.r_[pose_from_root(rec.T_L_root[0], *c)[:2, 3], 0.0]   # sim L -> regrounded L
    T_L[:, :3, 3] += shift
    np.testing.assert_allclose(T_L[:, :3, 3], rec.T_L_root[:, :3, 3], atol=1e-4)
    np.testing.assert_allclose(T_L[:, :3, :3], rec.T_L_root[:, :3, :3], atol=1e-4)
    # the fingertip midpoint at the HOLD angles (grasp_q_real), at the grasp-frame
    # pose, is where the skill's grasp pose puts it. (Task 10c: the grasp is the demo's
    # grasp_T_obj, no longer pinned on the cube centre, so the sampled cube is not the
    # reference; the run's plan is rebuilt from the same rng draws as run_episode.)
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.randomize import sample_randomization
    from grabette_simgen.runner import _style, plan_episode, rig_mounts
    from grabette_simgen.sampling import sample_scene
    g0 = load_grounding(RED_CUBE, spec)
    rng = np.random.default_rng(0)
    scene = sample_scene(spec, g0, rng)
    sample_randomization(spec.environment.randomize, scene, spec, rng, rig_mounts(emb.rig))
    plan = plan_episode(spec, scene, _style(g0, rng), emb.rig.scene_xml)
    T_grasp = next(w.T_L for w in plan.waypoints if w.grip == "track")
    q = np.asarray(e["grasp_q_real"])
    F = fingertip_point_in_root(-q[0], q[1])
    tip, want = (T_L[e["grasp_frame"]] @ F)[:3, 3], (T_grasp @ F)[:3, 3]
    assert np.hypot(*(tip - want)[:2]) < 0.01


# Known failure, NOT of the replay (re-anchoring is checked above): the grounded
# object pose is the fingertip midpoint at the grasp-FRAME angles (event-threshold
# crossing, fingers still wide), ~32 mm from the cube here (real data: median
# 20 mm), so the replayed fingers close beside the cube. Fix belongs in
# grounding.py (operator decision, see task-10 report). Task 10a-fix: the strict
# xfail XPASSed (seed 0 now draws another scene / default style, regrounded with the
# pose-origin offset and vision), so it was removed; the bias itself is NOT fixed.
# Task 10a-fix2: fails again (not_lifted) with the new grounding / medoid style; the
# strict xfail is restored for the same, still unfixed, grasp-frame bias.
# Task 10a-mount: XPASSes again (seed 0 draws another style: the cam0 mount draw shifts
# the rng stream; new grounding), so the marker is removed; the bias is still NOT fixed.
# Task 10c: the replay SUCCEEDS (fingers track the recorded angles), but the replayed
# physics path dips 1.57 mm below the table (pivot_bot_r, carry, t 3.07 s) where the
# recorded path was 0.38 mm (kinematic and in generation): re-commanding an ACHIEVED
# mocap path through the compliant weld sags again; same with lead 0 (1.55 mm), so not
# the finger timing. Strict xfail on that 1 mm check (task-10c report, Landing).
@pytest.mark.xfail(strict=True, reason="replayed weld path dips 1.57 mm below the table in "
                                       "carry (recorded 0.38 mm); task-10c report")
def test_replay_roundtrip_synthetic(roundtrip):
    """Replaying a successful scripted episode from its own grounding succeeds."""
    from grabette_simgen.replay import replay_episode
    spec, emb, rec, info, gr, ds = roundtrip
    ok, rinfo = replay_episode(spec, gr, ds, 0, emb)
    assert ok, rinfo["reason"]
    assert rinfo["max_table_penetration"] < 1e-3          # the scripted path cleared the table


def _fake_replay(fail_below: int):
    """Episodes with id < fail_below fail."""
    def fake(spec, grounding, clean_root, episode_id, emb):
        ok = episode_id >= fail_below
        return ok, {"reason": None if ok else "failed:inside", "max_table_penetration": 0.002,
                    "diag": {"episode": episode_id, "grasp_tilt_deg": 50.0 + episode_id}}
    return fake


@pytest.mark.parametrize("fail_below, code", [(0, 0), (100, 1)])   # 5 spread over ids 0-176
def test_cli_replay_real_exit_code_and_csv(tmp_path, monkeypatch, fail_below, code):
    import grabette_simgen.replay as replay
    monkeypatch.setattr(replay, "replay_episode", _fake_replay(fail_below))
    out = tmp_path / "replay.csv"
    res = CliRunner().invoke(main, ["replay-real", str(RED_CUBE), str(tmp_path), "--episodes", "5",
                                    "--min-rate", "0.8", "--out-csv", str(out)])
    assert res.exit_code == code, res.output + repr(res.exception)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 5
    assert {"episode", "success", "reason", "max_table_penetration_mm", "grasp_tilt_deg"} <= rows[0].keys()
    assert "success rate" in res.output and "penetration" in res.output


def test_failure_type():
    """Typed replay failures from the picked object's traces (release frame r = 4)."""
    from grabette_simgen.replay import failure_type
    near, lift = [0.01] * 6, [0.0, 0.02, 0.06, 0.08, 0.08, 0.0]
    inside = {"inside": False, "released": True, "settled": True}
    assert failure_type(True, {}, 0.08, near, lift, [False] * 6, 4) == ""
    assert failure_type(False, inside, 0.02, near, lift, [False] * 6, 4) == "not_grasped"
    far = [0.01, 0.01, 0.01, 0.05, 0.05, 0.05]          # leaves the fingers before r
    assert failure_type(False, inside, 0.08, far, lift, [False] * 6, 4) == "slipped"
    assert failure_type(False, inside, 0.08, near, lift, [False] * 6, 4) == "dropped_outside"
    assert failure_type(False, inside, 0.08, near, lift, [True] * 6, 4) == "inside_failed"
    assert failure_type(False, {"inside": True, "settled": False}, 0.08, near, lift,
                        [True] * 6, 4) == "other"


def test_replay_checks_fps():
    """The plan runs one waypoint per real frame: a dataset fps other than the
    embodiment's is refused."""
    import grabette_simgen.replay as replay
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec, pool=False)
    e = g.episodes[0]
    key = str(Path("/nonexistent").resolve())
    replay._CLEAN_CACHE[key] = ({e["episode"]: np.zeros((10, 8))}, 25)
    try:
        with pytest.raises(ValueError, match="fps 25"):
            replay.replay_episode(spec, g, Path("/nonexistent"), e["episode"], get_embodiment("floating"))
    finally:
        del replay._CLEAN_CACHE[key]


@pytest.mark.skipif(not CLEAN.is_dir(), reason="red-cube clean data absent")
# Brief: below 0.8, stop and report (no predicate / scene tuning). Task 10: 14/20.
# Task 10c ("track" fingers with one global lead): still 14/20 (all 163: 125 = 77%);
# landed below the gate by user decision. The failures are geometric (not_grasped:
# a fingertip never within 5 mm of the cube in 23/26; slipped during the carry;
# sim cube vs hold point p50 27 mm), see the task-10c report. Strict: a fix flips it.
@pytest.mark.xfail(strict=True, reason="real replay 14/20 = 70% < 0.8: geometry residual "
                                       "(task-10c report)")
def test_replay_real_rate():
    from grabette_simgen.replay import evenly_spaced, replay_episode
    spec, emb = load_task(RED_CUBE), get_embodiment("floating")
    gr = load_grounding(RED_CUBE, spec, pool=False)
    ids = [gr.episodes[i]["episode"] for i in evenly_spaced(len(gr.episodes), 20)]
    results = {i: replay_episode(spec, gr, CLEAN, i, emb) for i in ids}
    ok = sum(r[0] for r in results.values())
    table = {i: r[1]["reason"] for i, r in results.items() if not r[0]}
    assert ok / len(ids) >= 0.8, f"replay rate {ok}/{len(ids)}; failures {table}"
