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
    # grounded WITH the task spec, as the real pipeline does (simgen ground): the object
    # pose is localized in the (sim) wrist images. Without the spec it is the fingertip
    # midpoint at the grasp-FRAME angles, which the sequential close (Task 10f: fingers
    # ramp from sim open 0 at rest) puts 45 mm from the cube for the seed-0 episode, so
    # the replayed fingers closed beside it (task-10f report, fix round 3).
    gr = extract_grounding(ds, None, tmp, planes=planes, rig=rig, spec=spec)
    assert len(gr.episodes) == 1, gr.excluded
    return spec, emb, rec, info, gr, ds


@pytest.mark.needs_library
def test_replay_roundtrip_reanchoring(roundtrip):
    """The re-anchored clean path comes back as the sim path, in the same L up to a
    planar change (horizontal shift, plus a yaw since Task 14b's rest trimming): the regrounded L has its origin below the written pose frame at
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
    # regrounded L -> sim L, from the first written frame. Task 14b: the record's leading
    # rest is trimmed, so that frame is no longer the exact start pose: the two L differ by
    # a yaw (the hand's idle drift) and a horizontal shift, i.e. a planar transform.
    M = pose_from_root(rec.T_L_root[0], *c) @ np.linalg.inv(pose_from_root(T_L[0], *c))
    np.testing.assert_allclose(M[2], [0, 0, 1, 0], atol=1e-6)            # level, same height
    np.testing.assert_allclose(M[:2, 2], [0, 0], atol=1e-6)
    T_L = M @ T_L
    np.testing.assert_allclose(T_L[:, :3, 3], rec.T_L_root[:, :3, 3], atol=1e-4)
    np.testing.assert_allclose(T_L[:, :3, :3], rec.T_L_root[:, :3, :3], atol=1e-4)
    # Grasp vs the sampled cube (Task 10c: the grasp is the demo's grasp_T_obj, no longer
    # the fingertip midpoint pinned on the cube centre). Scene and style are the ones the
    # run recorded (info), not re-drawn: the plan's grasp pose is T_L_obj(sampled cube,
    # yaw snapped mod 90 deg toward the style's demo yaw) . grasp_T_obj, up to a z-only
    # table-clearance raise ...
    from grabette_simgen.runner import plan_episode
    from grabette_simgen.sampling import SceneSample
    from grabette_simgen.skills import DemoPath, SkillStyle
    sc, st = info["scene"], dict(info["style"])
    if st.get("demo") is not None:               # Task 10f: the style demo's hand path
        d = st["demo"]
        st["demo"] = DemoPath(**{**d, "t": np.asarray(d["t"]), "T": np.asarray(d["T"]),
                                 "tray_pose": None if d["tray_pose"] is None else tuple(d["tray_pose"])})
    scene = SceneSample(poses={k: tuple(v) for k, v in sc["poses"].items()},
                        start_T_L=np.asarray(sc["start_T_L"]), table_h0=sc["table_h0"])
    style = SkillStyle(**{k: np.asarray(v) if isinstance(v, list) else v for k, v in st.items()})
    plan = plan_episode(spec, scene, style, emb.rig.scene_xml)
    T_grasp = next(w.T_L for w in plan.waypoints if w.grip == "track")
    x, y, yaw = scene.poses["cube"]
    psi = yaw + (np.pi / 2) * round((style.obj_yaw_demo - yaw) / (np.pi / 2))
    T_obj = np.eye(4)
    T_obj[:3, :3] = [[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]]
    T_obj[:3, 3] = [x, y, 0.0125]
    want_T = T_obj @ style.grasp_T_obj
    # Task 22: rolled about its approach axis through the cube centre to the task's roll cap
    from grabette_simgen.skills import _body_roll, _roll_target, _wrap_pi, approach_roll
    cap = next(p for c in spec.solver for n, p in c.items() if n == "pick").get("approach_roll_cap_deg")
    roll = approach_roll(want_T[:3, :3])
    target = _roll_target(roll, None, cap)
    if target is not None:
        want_T = _body_roll(want_T, (np.linalg.inv(want_T) @ np.r_[x, y, 0.0125, 1.0])[:3],
                            _wrap_pi(target - roll))
    np.testing.assert_allclose(T_grasp[:3, :3], want_T[:3, :3], atol=1e-6)
    np.testing.assert_allclose(T_grasp[:2, 3], want_T[:2, 3], atol=1e-6)
    assert T_grasp[2, 3] >= want_T[2, 3] - 1e-9
    # ... and the regrounded path's fingertip midpoint at the HOLD angles, at the grasp
    # frame, is where that grasp pose puts it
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
# recorded path was 0.38 mm (kinematic and in generation). Isolation (task-10c report,
# fix round 1), same seed-0 episode: the trigger is the 10c GRASP GEOMETRY, not the
# replay fingers. 10c-generated episode: "track" replay 1.57 mm, old "close" replay
# 0.96 mm (and the cube is missed), lead 0 1.55 mm; the same scene generated with the
# old fingertip-pinned grasp: 0.0 mm with either replay. The grasp_T_obj pose sits at
# the table-clearance limit (generation 0.38 mm), and re-commanding that ACHIEVED path
# through the compliant weld sags ~1.2 mm more. Strict xfail on that 1 mm check.
# Task 10c fix round 2 (grasp_T_obj taken at the finger contact frame, new style pool):
# XPASSes (not isolated: the seed-0 draw now comes from the 156-style pool), marker removed.
# Task 10f: failed (not_lifted) with the sequential close. Cause (fix round 3, verified):
# the fixture grounded without the spec, so the replay cube sat at the fingertip midpoint
# at the grasp-frame angles, 45 mm from the generated cube. Replaying the generation's
# finger COMMAND instead of the recorded angles still failed (command - achieved at the
# hold ~ -0.04 rad: no lost squeeze), so the recorded actions are not the cause. With the
# fixture grounded with the spec (vision object pose, 13 mm off): passes. Marker removed.
# Task 22: failed with the RECORDED angles (not_lifted, max lift 3 mm) on the accurate pad hulls.
# Cause (review round 2, scratch grip_cmd_check.py): a recorded angle is where the pads just
# touch the cube, so replaying it gives no squeeze (thumb 0.0 N, finger 1.0 N at contact + 0.5 s;
# commanded = actual 53 deg); the old single-hull pads overfilled by ~4 mm and turned the same
# angle into a squeeze. The policies command the grasp projection (closure 1 -> full travel,
# the torque cap squeezes): replayed that way the episode lifts (16-18 N per pad at 1.6 N.m,
# 8-9 N at 0.8 N.m), so the roundtrip replays the projected gripper (user decision).
@pytest.mark.needs_library
def test_replay_roundtrip_synthetic(roundtrip, tmp_path):
    """Replaying a successful scripted episode from its own grounding succeeds, with the gripper
    as the policies command it: the clean data grasp-projected (grasp_projection_convert) and
    decoded (GraspProjection.decode)."""
    from grabette_dataset_tools.grasp_projection import GraspProjection
    from grabette_dataset_tools.grasp_projection_convert import convert_dataset
    from grabette_simgen.replay import _read_clean, replay_episode
    spec, emb, rec, info, gr, ds = roundtrip
    gp = tmp_path / "graspproj"
    convert_dataset(Path(ds), gp)
    actions, _, _ = _read_clean(gp)
    proj = GraspProjection()
    q = np.array([proj.decode(float(s), float(c)) for s, c in actions[0][:, 6:8]])
    ok, rinfo = replay_episode(spec, gr, ds, 0, emb, grip_real=q)
    assert ok, rinfo["reason"]
    assert rinfo["max_table_penetration"] < 1e-3          # the scripted path cleared the table


def _fake_replay(fail_below: int):
    """Episodes with id < fail_below fail."""
    def fake(spec, grounding, clean_root, episode_id, emb):
        ok = episode_id >= fail_below
        return ok, {"reason": None if ok else "failed:inside", "max_table_penetration": 0.002,
                    "diag": {"episode": episode_id, "grasp_tilt_deg": 50.0 + episode_id}}
    return fake


@pytest.mark.needs_library
@pytest.mark.parametrize("fail_below, code", [(0, 0), (100, 1)])   # 5 spread over ids 0-176
def test_cli_replay_real_exit_code_and_csv(tmp_path, monkeypatch, fail_below, code):
    import grabette_simgen.replay as replay
    monkeypatch.setattr(replay, "replay_episode", _fake_replay(fail_below))
    out = tmp_path / "replay.csv"
    res = CliRunner().invoke(main, ["replay-real", str(RED_CUBE), str(tmp_path), "--episodes", "5",
                                    "--min-rate", "0.8", "--out-csv", str(out), "--workers", "1"])   # monkeypatch: in-process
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


@pytest.mark.needs_library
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
def test_track_lead_matches_constant():
    """`simgen track-lead` on 3 episodes finds TRACK_LEAD_S within one 1/60 s (the
    constant was measured on 20); the embodiment's lead is restored afterwards."""
    from grabette_simgen.embodiments.floating import TRACK_LEAD_S
    from grabette_simgen.replay import measure_track_lead
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec, pool=False)
    emb = get_embodiment("floating", rig=g.rig)
    res = measure_track_lead(spec, g, CLEAN, emb, n=3)
    assert abs(res["lead_s"] - TRACK_LEAD_S) <= 1 / 60 + 1e-9, res["lead_s"]
    assert emb.track_lead_s == TRACK_LEAD_S


@pytest.mark.skipif(not CLEAN.is_dir(), reason="red-cube clean data absent")
# Brief: below 0.8, stop and report (no predicate / scene tuning). Task 10: 14/20.
# Task 10c ("track" fingers with one global lead): still 14/20 (all 163: 125 = 77%);
# landed below the gate by user decision. The failures are geometric (not_grasped:
# a fingertip never within 5 mm of the cube in 23/26; slipped during the carry;
# sim cube vs hold point p50 27 mm), see the task-10c report. Strict: a fix flips it.
# Fix round 2 (contact-frame grasp_T_obj; the replay does not use it): still 14/20, all
# 163 unchanged at 125 (77%). At the contact frame the failures' thumb pad is 3.8 mm off
# the cube (p50; successes -1.4), consistent with the per-device vision residual
# (gap-check report), not with the old 27 mm definitional gap.
# Task 10d (tray localized in the wrist images, estimated green-tray shape, release onset):
# 16/20 = 0.8, all 163: 143 (88%); the 4 remaining failures are not_grasped (50, 110, 145,
# 156). The xfail is removed: it passes at the gate exactly, with no margin.
def test_replay_real_rate():
    from grabette_simgen.replay import evenly_spaced, replay_episode
    spec, emb = load_task(RED_CUBE), get_embodiment("floating")
    gr = load_grounding(RED_CUBE, spec, pool=False)
    ids = [gr.episodes[i]["episode"] for i in evenly_spaced(len(gr.episodes), 20)]
    results = {i: replay_episode(spec, gr, CLEAN, i, emb) for i in ids}
    ok = sum(r[0] for r in results.values())
    table = {i: r[1]["reason"] for i, r in results.items() if not r[0]}
    assert ok / len(ids) >= 0.8, f"replay rate {ok}/{len(ids)}; failures {table}"
