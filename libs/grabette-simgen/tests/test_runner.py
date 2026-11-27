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


def _solve(seed0: int, n: int = 20) -> tuple[int, list]:
    spec, emb = load_task(RED_CUBE), get_embodiment("floating")
    ok, fails = 0, []
    for seed in range(seed0, seed0 + n):
        rec, success, info = run_episode(spec, emb, seed, render=False)
        assert rec.seed == seed
        ok += success
        if not success:
            fails.append((seed, info["reason"]))
    return ok, fails


def test_solve_red_cube_floating():
    ok, fails = _solve(0)
    assert ok >= 18, f"{ok}/20 succeeded, failures: {fails}"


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
