"""Per-episode OpenArm placement (Task 24): the search, the generation filter, the eval's
per_episode mode."""
import functools
import json
from pathlib import Path

import numpy as np
import pytest

import grabette_simgen
from grabette_simgen import arm_reach, simeval
from grabette_simgen.arm_reach import ArmReach, control_trajectory, searcher
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.embodiments.openarm import control_from_pose_frame
from grabette_simgen.grounding import load_grounding
from grabette_simgen.runner import UNREACHABLE_ARM, plan_episode, run_episode, sample_episode
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"


@functools.lru_cache(maxsize=1)
def _ctx():
    spec = load_task(RED_CUBE)
    return spec, load_grounding(RED_CUBE, spec)


@functools.lru_cache(maxsize=4)
def _traj(seed: int) -> np.ndarray:
    spec, g = _ctx()
    scene, _, style = sample_episode(spec, g, seed, g.rig)
    return control_trajectory(plan_episode(spec, scene, style, g.rig.scene_xml), g.rig, control_from_pose_frame(g.rig))


def test_spec_switch():
    """red_cube_green_tray turns the filter on; off, the spec hashes as before Task 24 (the style
    pool's hash at 7fd9bca)."""
    spec, _ = _ctx()
    assert spec.arm_reachable
    assert spec.model_copy(update={"arm_reachable": False}).spec_hash() == "2255dea76e6f"


def _same(a: ArmReach, b: ArmReach) -> bool:
    """Bit-identical search outcomes."""
    return (a.feasible == b.feasible and a.placement == b.placement and a.min_joint_margin == b.min_joint_margin
            and a.stage == b.stage and a.n_chains == b.n_chains and a.failure == b.failure
            and (a.T_L_base is None) == (b.T_L_base is None)
            and (a.T_L_base is None or np.array_equal(a.T_L_base, b.T_L_base)))


def test_search_feasible():
    """A reachable seed: the placement found is in the box and the whole episode is feasible
    there (Retargeter.chain at the returned base)."""
    s = searcher()
    C = _traj(0)
    a = s.search(C)
    assert a.feasible and a.stage in ("warm", "sweep", "climb")
    lo, hi = np.array(s.info["lo"]), np.array(s.info["hi"])
    assert np.all(np.array(a.placement) >= lo - 1e-9) and np.all(np.array(a.placement) <= hi + 1e-9)
    r = s.chain_at_base(C, a.T_L_base, a.placement[0])
    assert r.ok and r.min_joint_margin == a.min_joint_margin
    # the base: upright, the table (L z = 0) at the placement's depth below the shoulder
    np.testing.assert_allclose(a.T_L_base[:3, 2], [0, 0, 1], atol=1e-9)
    assert a.T_L_base[2, 3] == pytest.approx(-(s.info["shoulder_z"] - a.placement[0]), abs=1e-9)
    j = a.to_json()
    assert j["placement"]["table_below_shoulder"] == a.placement[0] and j["base_in_L"]["z"] == a.T_L_base[2, 3]
    assert "time_s" not in j and _same(ArmReach.from_json(j), a)       # metadata: no wall time, round trip


def test_search_order_independent():
    """Review C1: a seed's search does not depend on what was searched before, nor on the
    process: two search processes, seeds in opposite orders (and the caller's own history in
    between), give bit-identical results per seed. Seed 7 was order dependent before the fix."""
    from grabette_simgen.arm_reach import SearchProcess
    seeds = (7, 55, 64)
    a, b = SearchProcess(), SearchProcess()
    try:
        ra = {s: a.search(_traj(s)) for s in seeds}
        rb = {s: b.search(_traj(s)) for s in reversed(seeds)}
    finally:
        a.close()
        b.close()
    for s in seeds:
        assert _same(ra[s], rb[s]), (s, ra[s], rb[s])
        assert _same(ra[s], searcher().search(_traj(s))), s      # and this process's own client


def test_search_infeasible_reports_failure():
    """An episode no placement reaches (the same motion 3 m away from its start: outside every
    candidate's shell after the warm start) is infeasible, with the furthest failure."""
    C = _traj(0).copy()
    C[1:, 0, 3] += 3.0
    r = searcher().search(C)
    assert not r.feasible and r.placement is None and r.T_L_base is None and r.stage == "none"
    assert r.n_chains == 1                                   # the warm start only (shell prefilter)
    assert r.failure["n_steps"] == len(C) and r.failure["reason"]
    assert isinstance(r.failure["limits_at_fail"], list)


def _infeasible(*a, **k):
    return ArmReach(False, None, None, None, "none", 1, 0.0,
                    {"placement": [0.42, 0, 0, 0], "reason": "pos 20mm", "fail_step": 3, "n_steps": 50,
                     "limits_at_fail": ["r_arm_roll:lo"]})


def test_generation_rejects_unreachable(monkeypatch):
    """With the filter on, an unreachable draw fails as `unreachable_arm` before any simulation;
    a reachable one records its placement in the episode meta."""
    import grabette_simgen.runner as runner
    spec, g = _ctx()
    emb = get_embodiment("floating", rig=g.rig)
    with monkeypatch.context() as mp:
        mp.setattr(arm_reach, "episode_reach", _infeasible)
        mp.setattr(runner, "build_scene", lambda *a, **k: pytest.fail("simulated an unreachable draw"))
        rec, ok, info = run_episode(spec, emb, 0, grounding=g, render=False)
    assert rec is None and not ok and info["reason"] == UNREACHABLE_ARM
    assert info["arm_reach"]["failure"]["limits_at_fail"] == ["r_arm_roll:lo"]
    rec, _, info = run_episode(spec, emb, 0, grounding=g, render=False)
    assert rec.meta["arm_placement"]["feasible"] and rec.meta["arm_placement"] == info["arm_reach"]
    assert rec.meta["arm_placement"]["placement"] is not None


def test_recorded_placements(tmp_path):
    """The replay eval's stored placements: meta/simgen.json "arm_placement" by seed; none for a
    dataset generated without the filter; a misaligned list is an error."""
    from grabette_simgen.simeval_openarm import recorded_placements
    meta = tmp_path / "meta"
    meta.mkdir()
    j = _infeasible().to_json()
    (meta / "simgen.json").write_text(json.dumps({"seeds": [3, 5], "arm_placement": [j, None]}))
    assert recorded_placements(tmp_path) == {3: j}
    (meta / "simgen.json").write_text(json.dumps({"seeds": [3, 5]}))
    assert recorded_placements(tmp_path) == {}
    (meta / "simgen.json").write_text(json.dumps({"seeds": [3, 5], "arm_placement": [j]}))
    with pytest.raises(ValueError):
        recorded_placements(tmp_path)


def test_solve_fails_when_redraws_run_out(monkeypatch):
    """Review I3: solve fails (not a rate over fewer episodes) when the unreachable redraws leave
    fewer than N episodes within its 3N draws."""
    from click.testing import CliRunner

    import grabette_simgen.runner as runner
    from grabette_simgen.cli import main
    seeds = []

    def fake(spec, emb, seed, **kw):
        seeds.append(seed)
        if seed % 2:
            return None, False, {"reason": UNREACHABLE_ARM, "arm_reach": _infeasible().to_json()}
        return None, True, {"reason": None}
    monkeypatch.setattr(runner, "run_episode", fake)
    r = CliRunner().invoke(main, ["solve", str(RED_CUBE), "-n", "2", "--seed0", "0"])
    assert r.exit_code == 0 and seeds == [0, 1, 2] and "2/2" in r.output, r.output
    monkeypatch.setattr(runner, "run_episode", lambda spec, emb, seed, **kw: (
        None, False, {"reason": UNREACHABLE_ARM, "arm_reach": _infeasible().to_json()}) if seed else
        (None, True, {"reason": None}))
    r = CliRunner().invoke(main, ["solve", str(RED_CUBE), "-n", "2", "--seed0", "0"])
    assert r.exit_code == 1 and "only 1/2 episodes" in r.output, r.output


def test_style_sweep_redraws_unreachable(monkeypatch):
    """The style-pool sweep rejects an unreachable draw and redraws with the next seed after
    the requested ones (as generation draws the next seed)."""
    import grabette_simgen.runner as runner
    from grabette_simgen.style_pool import _sweep_one
    calls = []

    def fake(spec, emb, seed, **kw):
        calls.append(seed)
        if seed == 1:
            return None, False, {"reason": UNREACHABLE_ARM, "arm_reach": _infeasible().to_json()}
        return None, True, {"reason": None, "max_table_penetration": 0.0}
    monkeypatch.setattr(runner, "run_episode", fake)
    r = _sweep_one((RED_CUBE, "floating", 0, [0, 1, 2], None))
    assert calls == [0, 1, 2, 3]
    assert [x["seed"] for x in r["runs"]] == [0, 2, 3] and all(x["ok"] for x in r["runs"])
    assert [u["seed"] for u in r["unreachable"]] == [1] and r["seeds"] == [0, 1, 2]


def test_eval_per_episode_placement(monkeypatch):
    """`--placement per_episode` (the OpenArm default): the base where the seed's planned
    episode is reachable, no per-seed correction on top; an unreachable seed is excluded."""
    from grabette_simgen.embodiments.openarm import DEFAULT_PLACEMENT, PER_EPISODE, _arm_tools
    from grabette_simgen.frames import pose_from_root
    from grabette_simgen.simeval_openarm import OpenArmEvalEnv
    spec, g = _ctx()
    assert DEFAULT_PLACEMENT == PER_EPISODE
    arm = get_embodiment("openarm", rig=g.rig)
    assert arm.per_episode
    monkeypatch.setattr(arm, "_retargeter", "unused")          # the nominal mode's correction: never used
    env = OpenArmEvalEnv(spec, arm, g, simeval.Contract(None, None), render=False)
    seed = simeval.EVAL_SEED0
    env.reset(seed)
    pl = env.placement
    scene, _, style = sample_episode(spec, g, seed, g.rig)
    want = searcher().search(control_trajectory(plan_episode(spec, scene, style, g.rig.scene_xml), g.rig, arm.X))
    wj = want.to_json()
    assert pl.feasible and not pl.corrected
    assert {k: pl.reach[k] for k in ("placement", "T_L_base", "min_joint_margin")} == \
        {k: wj[k] for k in ("placement", "T_L_base", "min_joint_margin")}
    np.testing.assert_allclose(pl.T_world_base, arm.T_world_L(scene) @ want.T_L_base, atol=1e-12)
    kin, _, _ = _arm_tools()
    T_wP = pl.T_world_base @ kin.forward(pl.q0) @ arm.X           # the start joints reach the start
    T_wP0 = arm.T_world_L(scene) @ pose_from_root(scene.start_T_L, *g.rig.pose_correction)
    assert np.linalg.norm(T_wP[:3, 3] - T_wP0[:3, 3]) < 0.01
    assert env.stats()["arm"]["placement"]["per_episode"]["feasible"]
    assert env.stats()["arm"]["placement"]["per_episode_source"] == "search"
    env.close()
    # a replayed dataset's recorded placement is used as is (no search)
    env2 = OpenArmEvalEnv(spec, arm, g, simeval.Contract(None, None), render=False,
                          stored_placements={seed: wj})
    monkeypatch.setattr(arm_reach, "episode_reach", lambda *a: pytest.fail("searched a recorded seed"))
    env2.reset(seed)
    assert env2.reach_source == "dataset" and env2.placement.reach["placement"] == wj["placement"]
    env2.close()
    monkeypatch.undo()

    class Agent:
        n_inferences = 0

        def reset(self, seed):
            pass
    monkeypatch.setattr(arm_reach, "episode_reach", _infeasible)
    res, _ = simeval.run_episode(env, Agent(), seed)
    assert res["reason"] == UNREACHABLE_ARM
    s = simeval.summarize([res])
    assert s["episodes"] == 0 and s["unreachable_arm_seeds"] == [seed]
