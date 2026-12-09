"""Bottle M1 Task 3: the two-hand open-loop replay of a fused episode (replay_bimanual).

The episodes are SYNTHETIC (test_bottle.synthetic_episode: both hands rest, the left grasps the
bottle, the right approaches open, closes on the cap and turns 120 deg about the bottle axis),
written to parquet and replayed through the public entry point.
"""
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp
from test_bottle import synthetic_episode

from grabette_simgen import bottle, replay_bimanual as rb

# The synthetic cap is touched exactly at the recorded angles: these tests squeeze explicitly
# (the module default is the day-1 fitted set, squeeze 0).
PARAMS = {"cap_frictionloss": 0.05, "cap_damping": 0.002, "pad_friction": (1.5, 0.05, 0.001), "squeeze_rad": 0.1}


N_REST, N_MOVE = 30, 30                    # synthetic_episode's segments (then the twist, the hold)
N_RIGHT_REST = 10                          # the right hand leaves its rest here (a slower reach)
N_DESCEND, N_CLOSE = 10, 10                # the right hand's last approach frames: down, then close


def bimanual_episode(**kw):
    """synthetic_episode (Task 2) with a replayable approach: the left hand starts AT its grasp
    (standing there from frame 0; its linear rest-to-grasp move would sweep its closed fingers
    through the bottle), and the right hand leaves its rest at frame N_RIGHT_REST (a reach of
    < 20 mm per frame), comes over the cap from above with its fingers open, descends while
    closing, then finishes closing on it in place before the twist (its straight diagonal from
    the rest, fingers 0.9 open at the tilted twist pose, pushed the bottle over). The twist and
    the hold are unchanged; a `right_offset` still shifts the right path from its approach on."""
    df, poses = synthetic_episode(**kw)
    g = N_REST + N_MOVE                                    # the first twist frame
    left = [c for c in df.columns if c.startswith("left_")]
    df.loc[:g - 1, left] = df.loc[g, left].to_numpy()
    right_xyz = ["right_gc_x", "right_gc_y", "right_gc_z"]
    p0 = df.loc[g, right_xyz].to_numpy(float)              # the twist start (offset included)
    rest = df.loc[0, right_xyz].to_numpy(float)
    above = p0 + [0.0, 0.0, 0.06]
    a, b = N_RIGHT_REST, g - N_DESCEND - N_CLOSE
    s = np.linspace(0, 1, b - a)[:, None]
    df.loc[a:b - 1, right_xyz] = (1 - s) * rest + s * above
    s = np.linspace(0, 1, N_DESCEND)[:, None]
    df.loc[b:b + N_DESCEND - 1, right_xyz] = (1 - s) * above + s * p0
    df.loc[b + N_DESCEND:g - 1, right_xyz] = p0
    quat = ["right_gc_qx", "right_gc_qy", "right_gc_qz", "right_gc_qw"]   # turned on the way up
    key = Rotation.from_quat(df.loc[[a, g], quat].to_numpy(float))
    df.loc[a:b - 1, quat] = Slerp([0, 1], key)(np.linspace(0, 1, b - a)).as_quat()
    df.loc[b:g - 1, quat] = df.loc[g, quat].to_numpy(float)
    q_twist = df.loc[g, ["right_proximal", "right_distal"]].to_numpy(float)
    q_open = df.loc[N_REST, ["right_proximal", "right_distal"]].to_numpy(float)   # its approach opening
    df.loc[a:b - 1, ["right_proximal", "right_distal"]] = q_open
    s = np.linspace(0, 1, N_DESCEND + N_CLOSE)[:, None]      # closing while going down (the real
    df.loc[b:g - 1, ["right_proximal", "right_distal"]] = (1 - s) * q_open + s * q_twist   # demos)
    return df, poses


def _parquet(tmp_path, name="ep.parquet", **kw):
    df, _ = bimanual_episode(**kw)
    p = tmp_path / name
    df.to_parquet(p)
    return p, df


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    return _parquet(tmp_path_factory.mktemp("rb"))


def test_replay_turns_the_cap_and_open_fingers_do_not(clean, tmp_path):
    p, _ = clean
    r = rb.replay_episode(p, tmp_path / "closed", anchor_right_on_cap=False, params=PARAMS)
    assert r["success"], r
    assert r["twist_end_cap_deg"] >= rb.SUCCESS_DEG and r["reason"] is None
    assert r["bottle_tilt_deg"] < rb.MAX_TILT_DEG
    # I3 bookkeeping: the bottle held, the cap follows the hand relative to it (no overrun)
    assert abs(r["bottle_turn_deg"]) < 5.0 and not r["cap_overrun"] and r["success_no_overrun"]
    assert r["hand_rel_bottle_turn_deg"] == pytest.approx(r["hand_turn_deg"] - r["bottle_turn_deg"])
    assert r["pad_cap_slip_deg"] == pytest.approx(r["hand_rel_bottle_turn_deg"] - r["cap_turn_deg"])
    assert r["demo_turn_deg"] == pytest.approx(120.0, abs=10.0)
    assert r["unreliable_frames"] == {"left": 0, "right": 0}
    o = rb.replay_episode(p, tmp_path / "open", anchor_right_on_cap=False, fingers_open=True, params=PARAMS)
    assert not o["success"] and abs(o["max_cap_deg"]) < 5.0, o


def test_unreliable_frames_are_interpolated(tmp_path):
    """A right-hand stretch flagged unreliable and corrupted by a 100 mm / 60 deg jump: the driven
    path ignores it (interpolated between the reliable frames), no mocap step above 20 mm, and the
    twist run still spans the whole twist (60-99): the stretch does not end it (fix round 1, I1)."""
    df, _ = bimanual_episode()
    bad = slice(70, 79)                                   # 10 frames (.loc: inclusive), inside the twist
    df.loc[bad, "right_gc_x"] += 0.1
    df.loc[bad, ["right_gc_qx", "right_gc_qy", "right_gc_qz", "right_gc_qw"]] = [0.0, 0.5, 0.0, np.sqrt(0.75)]
    df.loc[bad, "right_reliable"] = False
    df.loc[bad, "right_source"] = "slam_aligned"
    p = tmp_path / "ep.parquet"
    df.to_parquet(p)
    geom = bottle.estimate_bottle(df)
    xml = bottle.build_bimanual_bottle_scene(geom, tmp_path / "scene", **{
        k: (tuple(v) if k == "pad_friction" else v) for k, v in PARAMS.items() if k != "squeeze_rad"})
    m = mujoco.MjModel.from_xml_path(str(xml))
    for anchor in (False, True):
        paths = rb.hand_paths(df, geom, anchor_right_on_cap=anchor)
        for hand, s in rb.SIDES.items():
            root = np.stack([bottle.root_from_gc(m, s, T)[:3, 3] for T in paths[hand]])
            steps = np.linalg.norm(np.diff(root, axis=0), axis=1)
            assert steps.max() < 0.020, (hand, anchor, steps.max())
    r = rb.replay_episode(p, tmp_path / "run", anchor_right_on_cap=False, params=PARAMS)
    assert r["unreliable_frames"] == {"left": 0, "right": 10}
    assert (r["frames"]["twist_start"], r["frames"]["twist_end"]) == (60, 99), r["frames"]
    assert r["demo_turn_deg"] == pytest.approx(120.0, abs=10.0)
    assert r["success"], r


def test_interpolate_unreliable_is_linear_and_slerp():
    t = np.arange(5.0)
    P = np.array([[0, 0, 0], [9, 9, 9], [9, 9, 9], [9, 9, 9], [4, 0, 0]], float)
    R = Rotation.from_euler("z", [[0], [50], [50], [50], [80]], degrees=True)
    rel = np.array([True, False, False, False, True])
    P2, R2 = rb.interpolate_unreliable(t, P, R, rel)
    np.testing.assert_allclose(P2[:, 0], [0, 1, 2, 3, 4])
    np.testing.assert_allclose(R2.as_euler("xyz", degrees=True)[:, 2], [0, 20, 40, 60, 80], atol=1e-9)


def test_anchor_right_on_cap_absorbs_a_15mm_offset(tmp_path):
    """The right path 15 mm off (inter-hand fusion error): anchored on the cap, the replay still
    turns it; the anchor offset found is the 15 mm."""
    p, _ = _parquet(tmp_path, right_offset=(0.015, 0.0, 0.0))
    r = rb.replay_episode(p, tmp_path / "anchored", anchor_right_on_cap=True, params=PARAMS)
    assert r["success"], r
    np.testing.assert_allclose(r["anchor_delta_mm"], [-15.0, 0.0, 0.0], atol=2.0)
    u = rb.replay_episode(p, tmp_path / "unanchored", anchor_right_on_cap=False, params=PARAMS,
                          stop_at_twist_end=True)
    assert not u["success"], u                            # the offset alone misses the cap


def test_without_squeeze_the_recorded_angles_do_not_grip(clean, tmp_path):
    """The recorded angles are the touching angles (Task 2 sizes the cap at them): squeeze 0
    transmits ~nothing on it, which is why these tests squeeze."""
    p, _ = clean
    r = rb.replay_episode(p, tmp_path / "s0", anchor_right_on_cap=False, params={**PARAMS, "squeeze_rad": 0.0},
                          stop_at_twist_end=True)
    assert not r["success"] and r["twist_end_cap_deg"] < 10.0, r


def test_twist_run_stops_before_the_pull_off(monkeypatch):
    """Twist-like frames after a pause (the real pull-off passes the twist rule too) are not
    part of the twist run; short gaps inside the twist are, and so is a long gap made of
    unreliable frames (bridged, I1)."""
    df, _ = bimanual_episode()
    k = np.r_[10:16, 20:31, 50:60]                        # gap 4 (kept), then 19 (pull-off)
    monkeypatch.setattr(bottle, "twist_frames", lambda ep: k)
    np.testing.assert_array_equal(rb.twist_run(df), np.r_[10:16, 20:31])
    df.loc[31:49, "right_reliable"] = False              # the 19-frame gap is a SLAM dropout
    np.testing.assert_array_equal(rb.twist_run(df), k)


def test_default_params_are_the_fitted_set():
    import json
    from pathlib import Path
    f = Path(__file__).parents[1] / "scripts" / "bottle_m1" / "params_fitted.json"
    fitted = json.loads(f.read_text())
    assert {k: (list(v) if isinstance(v, tuple) else v) for k, v in rb.DEFAULT_PARAMS.items()} == fitted


def test_anchor_ramps_in_before_the_approach_and_releases_after_the_twist(clean):
    _, df = clean
    g = bottle.estimate_bottle(df)
    P = rb.hand_paths(df, g, anchor_right_on_cap=True)
    w, t, a, k1 = P["anchor_weight"], P["t"], P["approach"], P["twist_end"]
    assert w[a] == 1.0 and np.all(w[a:k1 + 1] == 1.0)
    assert np.all(w[t <= t[a] - rb.ANCHOR_RAMP_S] == 0.0) and np.all(w[t >= t[k1] + rb.RELEASE_S] == 0.0)
    assert np.all(np.diff(w[:a + 1]) >= 0) and np.all(np.diff(w[k1:]) <= 0)
    U = rb.hand_paths(df, g, anchor_right_on_cap=False)
    np.testing.assert_allclose(P["right"][:, :3, 3] - U["right"][:, :3, 3], w[:, None] * P["delta"], atol=1e-12)


def test_finger_commands_squeeze_from_the_onsets_and_open_overrides(clean):
    _, df = clean
    g = bottle.estimate_bottle(df)
    P = rb.hand_paths(df, g, anchor_right_on_cap=False)
    a, lo = P["approach"], P["left_onset"]
    q = rb.finger_commands(P, 0.1, False)
    np.testing.assert_allclose(q["r"][a:] - P["right_q"][a:], 0.1)
    np.testing.assert_allclose(q["r"][:a], P["right_q"][:a])
    np.testing.assert_allclose(q["l"][lo:] - P["left_q"][lo:], 0.1)
    np.testing.assert_allclose(q["l"][:lo], P["left_q"][:lo])
    o = rb.finger_commands(P, 0.1, True)
    assert np.all(o["r"][a:] == 0.0)                     # open, no squeeze
    np.testing.assert_allclose(o["l"], q["l"])            # the left still holds
    assert 30 <= a < 60                                     # the synthetic approach: fingers open then close


def test_contact_check_rejection_reports_the_reason(clean, tmp_path, monkeypatch):
    p, _ = clean

    def broken(*a, **k):
        raise ValueError("broken bottle scene: at the grasp poses a hand geom sinks 9.0 mm")
    monkeypatch.setattr(bottle, "build_bimanual_bottle_scene", broken)
    r = rb.replay_episode(p, tmp_path / "x", anchor_right_on_cap=True, params=PARAMS)
    assert not r["success"] and r["reason"].startswith("contact check: broken") and r["max_cap_deg"] is None
    assert r["geometry"] is not None


def test_success_is_relative_to_the_demo_turn(clean, tmp_path):
    """Ruling B: success needs the cap at min_ratio x the demo's relative turn; a ratio above
    what the sim reaches fails, and the spec's 90 deg is reported apart."""
    p, _ = clean
    r = rb.replay_episode(p, tmp_path / "hi", anchor_right_on_cap=False, params=PARAMS, min_ratio=2.0,
                          stop_at_twist_end=True)
    assert not r["success"] and "demo ratio" in r["reason"]
    assert r["required_cap_deg"] == pytest.approx(2.0 * r["demo_rel_turn_deg"])
    assert r["success_90"] == (r["twist_end_cap_deg"] >= 90.0)
    assert r["transmission"] == pytest.approx(r["twist_end_cap_deg"] / r["demo_rel_turn_deg"])


def test_rejected_episode_reports_the_reason(tmp_path):
    p, _ = _parquet(tmp_path, right_twist_q=(0.9, 0.0))          # the fingers never close
    r = rb.replay_episode(p, tmp_path / "x", anchor_right_on_cap=True, params=PARAMS)
    assert not r["success"] and r["reason"].startswith("estimate: no twist") and r["max_cap_deg"] is None
    assert r["rejected"]


def test_cli_writes_episode_json_and_summary(clean, tmp_path):
    import json

    from click.testing import CliRunner

    from grabette_simgen.cli import main
    p, df = clean
    fused = tmp_path / "fused"
    fused.mkdir()
    df.to_parquet(fused / "episode_000000.parquet")
    out = tmp_path / "out"
    pf = tmp_path / "params.json"
    pf.write_text(json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in PARAMS.items()}))
    res = CliRunner().invoke(main, ["replay-bimanual", str(fused), "--episodes", "0", "--out", str(out),
                                    "--anchor-right-on-cap", "--workers", "1", "--params", f"@{pf}"])
    assert res.exit_code == 0, res.output
    s = json.loads((out / "summary.json").read_text())
    assert s["n"] == 1 and s["replayed"] == 1 and s["success"] == 1
    r = json.loads((out / "episode_000000.json").read_text())
    assert r["episode"] == 0 and r["anchor"] and r["success"] and r["params"]["squeeze_rad"] == 0.1


def test_clockwise_opening_replay(tmp_path):
    """open_sign -1 end to end: a demo that opens by turning -120 deg about +z; the turns and the
    cap read positive (opening) and the replay succeeds (final review m2)."""
    p, _ = _parquet(tmp_path, twist_deg=-120.0)
    r = rb.replay_episode(p, tmp_path / "cw", anchor_right_on_cap=False, params=PARAMS, stop_at_twist_end=True)
    assert r["geometry"]["open_sign"] == -1
    assert r["demo_rel_turn_deg"] == pytest.approx(120.0, abs=10.0) and r["hand_turn_deg"] > 100.0
    assert r["success"] and r["twist_end_cap_deg"] >= 90.0, r


def test_replay_pose_contacts_on_the_driven_poses(clean, tmp_path):
    """The build's contact metric on the poses the replay drives (final review I2): on the exact
    synthetic pinch the pinch point stays on the axis and the right pads touch the cap."""
    p, _ = clean
    r = rb.replay_episode(p, tmp_path / "pc", anchor_right_on_cap=True, params=PARAMS, stop_at_twist_end=True)
    c = r["replay_pose_contacts"]
    assert c["pinch_off_axis_mm"]["median"] < 2.0 and c["right_pads_vs_cap"]["touch"] > 0.9, c
    assert c["hand_vs_objects"]["p95_mm"] <= bottle.CONTACT_PENETRATION_MAX * 1e3


def test_summary_counts_a_divergence_as_a_replayed_failure():
    rows = [{"episode": 1, "success": False, "rejected": True, "reason": "estimate: no twist", "max_cap_deg": None},
            {"episode": 2, "success": False, "rejected": False, "reason": "sim diverged", "max_cap_deg": None},
            {"episode": 3, "success": True, "max_cap_deg": 50.0, "success_no_overrun": True}]
    s = rb.summary(rows)
    assert s["replayed"] == 2 and list(s["rejected"]) == [1] and s["diverged"] == [2] and s["success"] == 1


def test_cli_bad_params_is_a_usage_error(tmp_path):
    from click.testing import CliRunner

    from grabette_simgen.cli import main
    res = CliRunner().invoke(main, ["replay-bimanual", str(tmp_path), "--episodes", "0", "--out", str(tmp_path / "o"),
                                    "--params", "{not json", "--workers", "1"])
    assert res.exit_code == 2 and "--params" in res.output
