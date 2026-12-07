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
    return control_trajectory(plan_episode(spec, scene, style, g.rig.scene_xml), g.rig)


def test_spec_switch():
    """red_cube_green_tray turns the filter on; off, the spec hashes as before Task 24 (the style
    pool's hash at 7fd9bca)."""
    spec, _ = _ctx()
    assert spec.arm_reachable and spec.arm_collision_gate
    assert spec.model_copy(update={"arm_reachable": False, "arm_collision_gate": False}).spec_hash() == "2255dea76e6f"
    # Task 25: without the collision gate, the hash of Task 24 (b3c4503 / 7da05c6)
    assert spec.model_copy(update={"arm_collision_gate": False}).spec_hash() == "45adeac27670"
    with pytest.raises(ValueError):
        type(spec).model_validate({**spec.model_dump(), "arm_reachable": False})


def _traj_f(seed: int):
    """(control trajectory, finger trajectory) of a seed's plan."""
    from grabette_simgen.arm_reach import finger_trajectory
    spec, g = _ctx()
    scene, _, style = sample_episode(spec, g, seed, g.rig)
    plan = plan_episode(spec, scene, style, g.rig.scene_xml)
    return control_trajectory(plan, g.rig), finger_trajectory(plan)


def _same(a: ArmReach, b: ArmReach) -> bool:
    """Bit-identical search outcomes."""
    return (a.feasible == b.feasible and a.placement == b.placement and a.min_joint_margin == b.min_joint_margin
            and a.stage == b.stage and a.n_chains == b.n_chains and a.failure == b.failure
            and a.gate == b.gate and a.gap == b.gap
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
        # Task 25: with the collision gate (and the plan's fingers), interleaved with gate-off searches
        ga = {s: a.search(*_traj_f(s), gate=True) for s in seeds}
        gb = {s: b.search(*_traj_f(s), gate=True) for s in reversed(seeds)}
    finally:
        a.close()
        b.close()
    for s in seeds:
        assert _same(ra[s], rb[s]), (s, ra[s], rb[s])
        assert _same(ra[s], searcher().search(_traj(s))), s      # and this process's own client
        assert _same(ga[s], gb[s]), (s, ga[s], gb[s])
        assert _same(ga[s], searcher().search(*_traj_f(s), gate=True)), s
        assert ga[s].gate and not ra[s].gate
        if ga[s].feasible:                                       # a gated placement clears the margin
            assert ga[s].gap["min_mm"] >= 10.0 - 1e-9


# Task 29: one search + start chain per seed in a fresh client process (and its search process),
# every package imported from ROOT (argv[1]); prints one line per seed.
_INSTALL_PROBE = """
import hashlib, sys
import numpy as np
root = sys.argv[1]
sys.path.insert(0, root + "/libs/grabette-simgen/tests")
import grabette_simgen, gripette_core, openarm_gripette_model, openarm_gripette_simu
for m in (grabette_simgen, gripette_core, openarm_gripette_model, openarm_gripette_simu):
    assert m.__file__.startswith(root), m.__file__
from test_arm_reach import _traj
from grabette_simgen.arm_reach import SearchProcess
sp = SearchProcess()
try:
    for s in (5, 7, 55):
        r = sp.search(_traj(s))
        q = sp.chain_at_base(_traj(s), r.T_L_base, r.placement[0]).q if r.feasible else np.zeros(0)
        print(s, repr(r.to_json()), hashlib.sha1(np.asarray(q).tobytes()).hexdigest(), flush=True)
finally:
    sp.close()
"""


def test_search_install_path_independent(tmp_path):
    """Task 29: the same search and start chain are bit-identical whatever the process's heap
    layout (placo's task order canonicalised in gripette_core.Kinematics). Three runs: two install
    paths of different lengths (symlinks to this checkout's libs/ and robots/, imported via
    PYTHONPATH by the client and the search process), the second also under other glibc malloc
    tunables (no tcache / no fastbins: other task addresses). On the stock base (bfd8f8f) the
    tunables runs moved 3/3 seeds (placement, margin or start chain); an extracted tree at
    another path moved 5/5 feasible seeds (task-29 report)."""
    import os
    import subprocess
    import sys

    import gripette_core
    import gripette_sim
    import openarm_gripette
    import openarm_gripette_model
    import openarm_gripette_simu
    repo = Path(grabette_simgen.__file__).resolve().parents[3]
    mods = (grabette_simgen, gripette_core, gripette_sim, openarm_gripette, openarm_gripette_model,
            openarm_gripette_simu)
    projects = [Path(m.__file__).resolve().parents[1].relative_to(repo) for m in mods]
    out = []
    runs = (("a", None), ("b" + "x" * 150, "glibc.malloc.tcache_count=0"),
            ("b" + "x" * 150, "glibc.malloc.mxfast=0"))
    for name, tunables in runs:
        root = tmp_path / name
        if not root.exists():
            root.mkdir()
            for top in ("libs", "robots"):
                (root / top).symlink_to(repo / top, target_is_directory=True)
        env = dict(os.environ, PYTHONPATH=":".join(str(root / p) for p in projects))
        env.pop("GLIBC_TUNABLES", None)
        if tunables:
            env["GLIBC_TUNABLES"] = tunables
        r = subprocess.run([sys.executable, "-c", _INSTALL_PROBE, str(root)], env=env, capture_output=True,
                           text=True, cwd=tmp_path, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
        out.append(r.stdout.splitlines())
    assert len(out[0]) == 3 and out[0] == out[1] == out[2], out


def test_search_process_death_and_threads():
    """Re-review R1-m2 / R1-m4: a dead search process raises a RuntimeError saying so (not a bare
    BrokenPipeError / EOFError); the process runs with one BLAS / OpenMP thread whoever starts it."""
    from grabette_simgen.arm_reach import SearchProcess
    from grabette_simgen.pool import THREAD_VARS
    sp = SearchProcess()
    env = Path(f"/proc/{sp.proc.pid}/environ").read_bytes().split(b"\0")
    assert all(f"{k}=1".encode() in env for k in THREAD_VARS)
    sp.proc.kill()
    sp.proc.wait()
    with pytest.raises(RuntimeError, match="search process .* died"):
        sp.search(_traj(0))
    sp.close()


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


def _colliding(*a, **k):
    return ArmReach(False, None, None, None, "none", 9, 0.0,
                    {"cause": "arm_collision", "placement": [0.42, 0, 0, 0], "reason": "self collision -1.0 mm < 10 mm: a / b",
                     "fail_step": 3, "n_steps": 50, "limits_at_fail": [], "n_chain_feasible": 2,
                     "collision_kinds": {"self": 2}}, gate=True)


def test_generation_rejects_colliding(monkeypatch):
    """Task 25: with the gate on (the task's switch), the search is asked to gate; a draw whose
    reaching placements all collide fails as `arm_collision` before any simulation; solve
    redraws it like an unreachable one and reports the cause."""
    from click.testing import CliRunner

    import grabette_simgen.runner as runner
    from grabette_simgen.cli import main
    from grabette_simgen.runner import ARM_COLLISION
    spec, g = _ctx()
    emb = get_embodiment("floating", rig=g.rig)
    asked = []
    with monkeypatch.context() as mp:
        mp.setattr(arm_reach, "episode_reach", lambda plan, rig, gate=False: asked.append(gate) or _colliding())
        mp.setattr(runner, "build_scene", lambda *a, **k: pytest.fail("simulated a colliding draw"))
        rec, ok, info = run_episode(spec, emb, 0, grounding=g, render=False)
    assert asked == [True] and rec is None and not ok and info["reason"] == ARM_COLLISION
    assert ArmReach.from_json(info["arm_reach"]).cause == ARM_COLLISION
    monkeypatch.setattr(runner, "run_episode", lambda spec, emb, seed, **kw: (
        None, False, {"reason": ARM_COLLISION, "arm_reach": _colliding().to_json()}) if seed == 1 else
        (None, True, {"reason": None}))
    r = CliRunner().invoke(main, ["solve", str(RED_CUBE), "-n", "2", "--seed0", "0"])
    assert r.exit_code == 0 and "2/2" in r.output and "arm_collision" in r.output and "all colliding" in r.output, r.output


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
    want = searcher().search(*_traj_f(seed), gate=spec.arm_collision_gate)          # as the eval searches
    wj = want.to_json()
    assert pl.feasible and not pl.corrected
    assert {k: pl.reach[k] for k in ("placement", "T_L_base", "min_joint_margin")} == \
        {k: wj[k] for k in ("placement", "T_L_base", "min_joint_margin")}
    np.testing.assert_allclose(pl.T_world_base, arm.T_world_L(scene) @ want.T_L_base, atol=1e-12)
    kin, _, _ = _arm_tools()
    T_wP = pl.T_world_base @ kin.forward(pl.q0)                   # the start joints reach the start (control frame = P)
    T_wP0 = arm.T_world_L(scene) @ pose_from_root(scene.start_T_L, *g.rig.pose_correction)
    assert np.linalg.norm(T_wP[:3, 3] - T_wP0[:3, 3]) < 0.01
    assert env.stats()["arm"]["placement"]["per_episode"]["feasible"]
    assert env.stats()["arm"]["placement"]["per_episode_source"] == "search"
    env.close()
    # a replayed dataset's recorded placement is used as is (no search)
    env2 = OpenArmEvalEnv(spec, arm, g, simeval.Contract(None, None), render=False,
                          stored_placements={seed: wj})
    monkeypatch.setattr(arm_reach, "episode_reach", lambda *a, **k: pytest.fail("searched a recorded seed"))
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
