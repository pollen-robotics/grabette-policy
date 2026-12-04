import functools
import math
from pathlib import Path

import numpy as np
import pytest

import grabette_simgen
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.grounding import load_grounding
from grabette_simgen.runner import run_episode
from grabette_simgen.sampling import (STYLE_JITTER_DEG, STYLE_JITTER_Q, PlacementError,
                                      sample_scene, sample_style)
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"


@functools.lru_cache(maxsize=1)
def _task():
    spec = load_task(RED_CUBE)
    return spec, load_grounding(RED_CUBE, spec)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _without_min_distance(spec):
    placement = {k: p.model_copy(update={"min_distance": {}}) for k, p in spec.placement.items()}
    return spec.model_copy(update={"placement": placement})


def _cube_tray_dist(spec, g, n=2000):
    rng = np.random.default_rng(0)
    return np.array([math.dist(s.poses["cube"][:2], s.poses["tray"][:2])
                     for s in (sample_scene(spec, g, rng) for _ in range(n))])


def test_grounded_samples_cover_real():
    """2000 grounded scenes: p10-p90 of the cube->tray distance within +-15% of the demos'.

    Measured without the task's `min_distance` (tray-cube >= 0.15 m), which by
    design cuts the demos' lower tail (p10 0.152 m, min 0.037 m)."""
    spec, g = _task()
    d = _cube_tray_dist(_without_min_distance(spec), g)
    real = [math.dist(e["object_pose_L"][:2], e["target_pose_L"][:2]) for e in g.episodes]
    p_sim, p_real = np.percentile(d, [10, 90]), np.percentile(real, [10, 90])
    np.testing.assert_allclose(p_sim, p_real, rtol=0.15)


def test_min_distance_holds():
    spec, g = _task()
    assert _cube_tray_dist(spec, g, 500).min() >= 0.15


def test_start_pose_and_table_h0_from_the_drawn_episode():
    """start_T_L and table_h0 are one real episode's (unjittered), and the camera starts
    table_h0 above the table top (L z = 0)."""
    spec, g = _task()
    rng = np.random.default_rng(1)
    for _ in range(50):
        s = sample_scene(spec, g, rng)
        hits = [e for e in g.episodes if np.allclose(e["start_T_L"], s.start_T_L, atol=1e-12)]
        assert hits and any(e["table_h0"] == s.table_h0 for e in hits)
        # table_h0 is the depth camera's (= dataset pose frame's) height; the scene root
        # differs from it by the rig's pose-origin correction (Task 10a-fix2)
        from grabette_simgen.frames import pose_from_root
        P = pose_from_root(s.start_T_L, g.rig.pose_origin_offset_m, g.rig.pose_origin_rotvec_deg)
        assert P[2, 3] == pytest.approx(s.table_h0)
        np.testing.assert_allclose(P[:2, 3], 0.0, atol=1e-12)      # L origin below it


def test_impossible_constraint_raises():
    spec, g = _task()
    tray = spec.placement["tray"].model_copy(update={"min_distance": {"cube": 5.0}})
    spec = spec.model_copy(update={"placement": {**spec.placement, "tray": tray}})
    with pytest.raises(PlacementError, match="min_distance"):
        sample_scene(spec, g, np.random.default_rng(0), max_attempts=50)


def test_infeasible_raises():
    spec, g = _task()
    with pytest.raises(PlacementError, match="feasible"):
        sample_scene(spec, g, np.random.default_rng(0), feasible=lambda s: False, max_attempts=20)


def test_grounded_needs_grounding():
    spec, _ = _task()
    with pytest.raises(ValueError, match="grounding"):
        sample_scene(spec, None, np.random.default_rng(0))


def _source(g, style):
    """The real episodes a style can come from: (grasp tilt, grasp_q_real) within the
    jitter; the tilt of the episode's grasp_T_obj (the contact-frame pose, Task 10c)."""
    def tilt(T):
        return math.degrees(math.acos(np.clip(-np.asarray(T)[2, 2], -1.0, 1.0)))
    return [e for e in g.episodes
            if abs(tilt(e["grasp_T_obj"]) - tilt(style.grasp_T_obj)) <= STYLE_JITTER_DEG + 1e-6
            and np.all(np.abs(np.subtract(e["grasp_q_real"], style.grasp_q_real))
                       <= STYLE_JITTER_Q + 1e-9)]


def test_fallback_tray_yaw_wrapped_for_statistics():
    """A release-point fallback tray yaw (the hand heading) enters the jitter statistics
    wrapped into the tray's yaw period, as the vision yaws are (Task 10e)."""
    from grabette_simgen.localize import tray_period
    from grabette_simgen.sampling import _stat_pose
    spec, _ = _task()
    per = tray_period(spec.objects["tray"])
    e = {"target_pose_L": [0.1, 0.2, math.radians(64.0)], "target_pose_source": "release_point"}
    yaw = _stat_pose(e, "target_pose_L", spec)[2]
    assert -per / 2 <= yaw < per / 2
    assert math.degrees(yaw) == pytest.approx(64.0 - math.degrees(per))
    e["target_pose_source"] = "vision"                         # already wrapped by localize
    assert _stat_pose(e, "target_pose_L", spec) == e["target_pose_L"]


def test_style_is_one_real_episode():
    """Every sampled style is ONE real episode's style (never mixed across demos): its
    (tilt, grasp_q_real) matches some episode within the jitter, and that same episode
    also gives the pregrasp distance, transit height and the grasp orientation."""
    _, g = _task()
    rng = np.random.default_rng(0)
    assert STYLE_JITTER_DEG <= 2.0 and STYLE_JITTER_Q <= 0.05
    for _ in range(300):
        style = sample_style(g, rng)
        src = [e for e in _source(g, style)
               if e["pregrasp_dist"] == style.pregrasp_dist and e["transit_h"] == style.transit_h]
        assert src, "style matches no single real episode"
        e = src[0]
        R_obj = np.asarray(e["grasp_T_obj"])[:3, :3]                 # contact-frame grasp
        # orientation jitter: rotation angle between the episode's grasp and the style's
        cos = (np.trace(R_obj.T @ style.grasp_T_obj[:3, :3]) - 1) / 2
        assert math.degrees(math.acos(np.clip(cos, -1, 1))) <= STYLE_JITTER_DEG + 1e-6
        # the same episode's grasp pose (centre-relative position, jitter = a rotation
        # about the object centre) and finger trajectory (+ the same finger jitter)
        assert np.linalg.norm(style.grasp_T_obj[:3, 3]) == pytest.approx(
            np.linalg.norm(np.asarray(e["grasp_T_obj"])[:3, 3]), abs=1e-9)
        assert style.obj_yaw_demo == e["object_pose_L"][2]
        dq = np.subtract(style.grasp_q_real, e["grasp_q_real"])
        traj = np.asarray(e["grip_traj_real"])
        np.testing.assert_allclose(style.grip_traj_real, np.c_[traj[:, :1], traj[:, 1:] + dq])


def test_style_pool_whitelist():
    """The task's style_pool.json (styles that succeed in sim) is loaded with the
    grounding, and sample_style only draws from it."""
    _, g = _task()
    ids = [g.episodes[i]["episode"] for i in g.style_pool]
    assert 0 < len(ids) < len(g.episodes)
    # the low-distal grasp mode survives the filtering
    assert np.mean([g.episodes[i]["grasp_q_real"][1] < 0.3 for i in g.style_pool]) > 0
    rng = np.random.default_rng(3)
    for _ in range(200):
        style = sample_style(g, rng)
        src = [e for e in _source(g, style) if e["pregrasp_dist"] == style.pregrasp_dist]
        assert src and src[0]["episode"] in ids


def test_style_paired_with_scene():
    """With a scene, the style comes from one of the PAIR_K pool demos nearest the scene's
    geometry (Task 10f), carries that demo's hand path when the pool file has it, and the
    nearest demo of a scene bootstrapped from a pool episode with no jitter is that episode."""
    from grabette_simgen.replay import scene_from_episode
    from grabette_simgen.sampling import PAIR_K, nearest_styles
    spec, g = _task()
    rng = np.random.default_rng(5)
    for _ in range(50):
        scene = sample_scene(spec, g, rng)
        near = nearest_styles(g, list(g.style_pool), scene, spec)
        assert len(near) == PAIR_K and set(near) <= set(g.style_pool)
        style = sample_style(g, rng, scene, spec)
        src = [i for i in near if g.episodes[i]["object_pose_L"][2] == style.obj_yaw_demo
               and g.episodes[i]["pregrasp_dist"] == style.pregrasp_dist]
        assert src, "style not among the nearest demos"
        if g.demo_paths:
            assert style.demo is not None and style.reach_idle_s == style.demo.t_onset
    i = g.style_pool[7]
    own = scene_from_episode(spec, g.episodes[i])
    assert nearest_styles(g, list(g.style_pool), own, spec)[0] == i


def test_pairing_without_target(monkeypatch):
    """With no grounded target (a pick-only task), the pairing still sorts by the start ->
    object geometry instead of returning the whole pool (grab_coke_can: a left-can scene got
    right-can styles): the scene bootstrapped from a pool episode pairs with that episode."""
    import grabette_simgen.grounding as grounding
    from grabette_simgen.replay import scene_from_episode
    from grabette_simgen.sampling import PAIR_K, nearest_styles
    spec, g = _task()
    monkeypatch.setattr(grounding, "grounded_target", lambda spec: (None, None))
    i = g.style_pool[7]
    own = scene_from_episode(spec, g.episodes[i])
    near = nearest_styles(g, list(g.style_pool), own, spec)
    assert len(near) == PAIR_K and near[0] == i
    # only the start -> object vector counts: moving the tray changes nothing
    moved = scene_from_episode(spec, g.episodes[i])
    tname = next(n for n, p in spec.placement.items() if p.from_grounding == "target_pose")
    moved.poses[tname] = [moved.poses[tname][0] + 0.2, moved.poses[tname][1] - 0.2, 1.0]
    assert nearest_styles(g, list(g.style_pool), moved, spec) == near


def test_nearest_scenes():
    """nearest_scenes sorts candidate scenes by their pairing distance to an episode: the
    scene bootstrapped from that episode comes first, and it is the inverse of
    nearest_styles (the style of that episode is the nearest to that scene)."""
    from grabette_simgen.replay import scene_from_episode
    from grabette_simgen.sampling import nearest_scenes, nearest_styles
    spec, g = _task()
    rng = np.random.default_rng(3)
    i = g.style_pool[4]
    scenes = {s: sample_scene(spec, g, rng) for s in range(20)}
    scenes[99] = scene_from_episode(spec, g.episodes[i])
    order = nearest_scenes(g.episodes[i], scenes, spec)
    assert sorted(order) == sorted(scenes) and order[0] == 99
    assert nearest_styles(g, list(g.style_pool), scenes[order[0]], spec)[0] == i


def test_style_keeps_distal_modes():
    """Both real distal modes are sampled (low ~0: 34/163 demos, main ~0.74)."""
    _, g = _task()
    rng = np.random.default_rng(0)
    distal = np.array([sample_style(g, rng).grasp_q_real[1] for _ in range(500)])
    real = np.array([e["grasp_q_real"][1] for e in g.episodes])
    pool = getattr(g, "style_pool", None)
    if pool is not None:
        real = real[pool]
    assert abs((distal < 0.3).mean() - (real < 0.3).mean()) < 0.06


@functools.lru_cache(maxsize=None)
def _solve(seed0: int, n: int = 20):
    spec, g = _task()
    emb = get_embodiment("floating")
    out = []
    for seed in range(seed0, seed0 + n):
        _, ok, info = run_episode(spec, emb, seed, grounding=g, render=False)
        out.append((seed, ok, info))
    return out


# Task 10a-fix: 13/20 and 12/20, mostly table_penetration AT FRAME 0 (36/163 grounded
# start poses below the table with the per-device t-only offset). Task 10a-fix2 (measured
# hand-eye correction dR, t): 4/163 start poses below -1 mm (min -14.7 mm), still above
# the brief's 2/163; seed0 2000 now passes (strict xfail removed for it), 1000 still fails.
# Task 10a-mount (regrounded with per-unit cam0 mounts): 2000 is 18/20 (2002, 2007
# not_lifted), 1000 is 16/20.
# Task 10c (grasp_T_obj + "track" demo finger angles, new style pool): 2000 is 20/20,
# 1000 is 18/20 (1002, 1017 table_penetration), so the strict xfail on 1000 is removed.
# Task 10f (warped demo paths, paired styles, sequential close): 2000 is 20/20, 1000 is
# 17/20 and FAILS this test: 1002, 1017 table_penetration at frame 0 (grounded start
# poses below the table, as before) and 1000 not_lifted (style 35 + jitter: the cube
# slips during the demo's slow pre-lift drift; fallback carry lifts it). See task-10f report.
# Task 10f fix round 1 (warped carry from the demo lift-off): 1000 is 18/20 (1002, 1017
# table_penetration at frame 0), 2000 is 20/20. Fix round 2 (lift-off at 3 mm / 1 deg):
# same, 1000 18/20 (1002, 1017 frame 0), 2000 20/20. Task 10g (eased warped phase ends,
# 0.1 s hold at the squeeze, pool regenerated 156/163): same, 1000 18/20 (1002, 1017 frame
# 0), 2000 20/20.
@pytest.mark.parametrize("seed0", [2000, 1000])
def test_solve_grounded(seed0):
    res = _solve(seed0)
    ok = sum(r[1] for r in res)
    assert ok >= 18, f"{ok}/20, failures: {[(s, i['reason']) for s, k, i in res if not k]}"


@pytest.mark.parametrize("seed0", [2000, 1000])
def test_grounded_no_table_penetration(seed0):
    """All gripper geometry (visual meshes included) stays within 1 mm of the table top."""
    pens = [i["max_table_penetration"] for _, ok, i in _solve(seed0) if ok]
    assert pens and max(pens) <= 1e-3, f"max table penetration {max(pens) * 1000:.2f} mm"
