import functools
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

import grabette_simgen
from grabette_simgen.cli import main
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.runner import run_episode
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"


@functools.lru_cache(maxsize=None)
def _solve(seed0: int, n: int = 20) -> tuple[int, list, list]:
    """(successes, [(seed, reason)] failures, [info] of every episode); cached per seed0."""
    spec, emb = load_task(RED_CUBE), get_embodiment("floating")
    ok, fails, infos = 0, [], []
    for seed in range(seed0, seed0 + n):
        rec, success, info = run_episode(spec, emb, seed, render=False)
        assert rec.seed == seed
        ok += success
        infos.append((success, info))
        if not success:
            fails.append((seed, info["reason"]))
    return ok, fails, infos


@pytest.mark.parametrize("seed0", [0, 1000])
def test_solve_red_cube_floating(seed0):
    ok, fails, _ = _solve(seed0)
    assert ok >= 18, f"{ok}/20 succeeded, failures: {fails}"


@pytest.mark.parametrize("seed0", [0, 1000])
def test_no_table_penetration(seed0):
    """Gripper vs tabletop: deepest contact <= 1 mm on every successful episode."""
    _, _, infos = _solve(seed0)
    pens = [info["max_table_penetration"] for ok, info in infos if ok]
    assert pens and max(pens) <= 1e-3, f"max table penetration {max(pens) * 1000:.2f} mm"


def test_table_penetration_fails_episode(monkeypatch):
    """Above 1 mm of gripper-table penetration the episode fails with that reason
    (forced: grasp 3 cm too low and the skill's table-clearance raise disabled)."""
    import grabette_simgen.runner as runner
    import grabette_simgen.skills as skills
    style = skills.default_style()
    style.grasp_offset_obj = np.asarray(style.grasp_offset_obj) - [0, 0, 0.03]
    monkeypatch.setattr(skills, "TABLE_CLEARANCE", -1.0)
    monkeypatch.setattr(runner, "_style", lambda g, rng: style)
    _, ok, info = run_episode(load_task(RED_CUBE), get_embodiment("floating"), 0, render=False)
    assert info["max_table_penetration"] > 1e-3
    assert not ok and info["reason"] == "table_penetration"


# A pinch touches the cube with the pad ends: every cube contact lies within
# PINCH_TIP_R of its pad's tip site, measured in the oak_l x-z plane (the plane
# the fingers close in; the pads are 46 mm wide along oak y, so y is ignored).
# The cube is 25 mm, so a contact patch centred on the tip reaches 12.5 mm; a
# power grasp holds it deeper in the jaw (Task 6: cube centre ~25 mm deep).
PINCH_TIP_R = 0.015


def test_grasp_is_pinch():
    """At the grasp hold (seed 0), only the two fingertip pads touch the cube, both of
    them, each near its tip (no palm / grip_r body geom other than the thumb tip)."""
    from grabette_simgen.embodiments.floating import CLOSE_RAMP_S
    from grabette_simgen.randomize import sample_randomization
    from grabette_simgen.runner import _style, plan_episode
    from grabette_simgen.sampling import sample_scene
    from grabette_simgen.scene import build_scene

    spec, emb = load_task(RED_CUBE), get_embodiment("floating")
    rng = np.random.default_rng(0)
    scene = sample_scene(spec, None, rng)
    rand = sample_randomization(spec.environment.randomize, scene, spec, rng)
    model, idx = build_scene(spec, emb, scene, rand)
    sim = emb.make_sim(model)
    emb.reset(sim, scene)
    plan = plan_episode(spec, scene, _style(None, rng))
    k_close = next(i for i, w in enumerate(plan.waypoints) if w.grip == "close")
    t_close, t_lift = plan.waypoints[k_close].t, plan.waypoints[k_close + 1].t
    assert t_lift - t_close > CLOSE_RAMP_S + 0.2
    tips = idx.finger_tip_geoms
    site_of = {tips[0]: model.site("thumb_tip").id, tips[1]: model.site("finger_tip").id}
    root = model.body("grabette_root").id
    cube = set(idx.geoms["cube"])
    gripper = set(idx.gripper_bodies)
    per_frame = []

    def cb(k, s):
        t = k / 30
        if not (t_lift - 0.2 <= t <= t_lift):
            return
        d = s.data
        touching, far = set(), []
        R = d.xmat[root].reshape(3, 3)
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in cube:
                g1, g2 = g2, g1
            if g2 not in cube or model.geom_bodyid[g1] not in gripper:
                continue
            touching.add(g1)
            if g1 in site_of:
                r = R.T @ (c.pos - d.site_xpos[site_of[g1]])        # in oak_l
                if np.hypot(r[0], r[2]) > PINCH_TIP_R:
                    far.append((model.geom(g1).name, float(np.hypot(r[0], r[2]))))
        per_frame.append((k, touching, far))

    emb.execute(sim, plan, cb, render=False)
    assert per_frame
    for k, touching, far in per_frame:
        names = {model.geom(g).name for g in touching}
        assert touching == set(tips), f"frame {k}: gripper geoms on the cube: {names}"
        assert not far, f"frame {k}: contacts away from the tips: {far}"


def test_run_episode_deterministic():
    spec, emb = load_task(RED_CUBE), get_embodiment("floating")
    a, ok_a, info_a = run_episode(spec, emb, 7, render=False)
    b, ok_b, info_b = run_episode(spec, emb, 7, render=False)
    np.testing.assert_array_equal(a.T_L_oak, b.T_L_oak)
    np.testing.assert_array_equal(a.grip_q, b.grip_q)
    assert ok_a == ok_b and info_a == info_b
    assert set(info_a["predicates"]) == {"inside", "released", "settled"}


def test_head_camera_not_implemented():
    spec = load_task(RED_CUBE)
    spec = spec.model_copy(update={"cameras": ["wrist", "head"]})
    with pytest.raises(NotImplementedError, match="head camera"):
        run_episode(spec, get_embodiment("floating"), 0, render=False)


def test_openarm_not_implemented():
    with pytest.raises(NotImplementedError, match="openarm"):
        get_embodiment("openarm")


def test_check_cli_passes():
    res = CliRunner().invoke(main, ["check", str(RED_CUBE), "--seeds", "5"])
    assert res.exit_code == 0, res.output
    assert "PASS" in res.output


def test_solve_cli_exit_code():
    args = ["solve", str(RED_CUBE), "-n", "2", "--embodiment", "floating"]
    ok = CliRunner().invoke(main, [*args, "--min-rate", "0"])
    assert ok.exit_code == 0, ok.output
    assert "success rate" in ok.output
    # a rate above 1 can never be met -> exit code 1
    bad = CliRunner().invoke(main, [*args, "--min-rate", "1.01"])
    assert bad.exit_code == 1, bad.output


def test_run_episode_info_has_sampled_scene_and_randomization():
    import json
    _, _, info = run_episode(load_task(RED_CUBE), get_embodiment("floating"), 3, render=False)
    assert set(info["scene"]) >= {"poses", "start_T_L", "table_h0"}
    assert "light_intensity" in info["randomization"]
    json.dumps(info["scene"]), json.dumps(info["randomization"])   # JSON-able
