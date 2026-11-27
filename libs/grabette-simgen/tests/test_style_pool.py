import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

import grabette_simgen
from grabette_simgen.cli import main
from grabette_simgen.grounding import STYLE_POOL, Grounding, file_sha256, load_grounding
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"


def _copy_task(dst: Path) -> Path:
    for f in ("task.yaml", "grounding.json", STYLE_POOL):
        shutil.copy(RED_CUBE / f, dst / f)
    return dst


def test_committed_pool_matches_grounding():
    prov = json.loads((RED_CUBE / STYLE_POOL).read_text())["provenance"]
    assert prov["grounding_sha256"] == file_sha256(RED_CUBE / "grounding.json")
    assert prov["spec_hash"] == load_task(RED_CUBE).spec_hash()


def test_tampered_grounding_raises(tmp_path):
    task = _copy_task(tmp_path)
    g = task / "grounding.json"
    g.write_text(g.read_text() + "\n")             # any change -> another sha256
    with pytest.raises(ValueError, match="sha256"):
        load_grounding(task, load_task(task))
    assert load_grounding(task, load_task(task), pool=False).style_pool is None


def test_spec_change_warns(tmp_path):
    task = _copy_task(tmp_path)
    y = task / "task.yaml"
    y.write_text(y.read_text().replace("Pick the red cube", "Pick the red block"))
    with pytest.warns(UserWarning, match="spec hash"):
        load_grounding(task, load_task(task))


def test_style_pool_cli(tmp_path):
    """`simgen style-pool` on a 3-episode grounding, 1 seed: writes a pool the loader accepts."""
    task = _copy_task(tmp_path)
    (task / STYLE_POOL).unlink()
    g = Grounding.from_json(task / "grounding.json")
    Grounding(episodes=g.episodes[:3], excluded=[], meta=g.meta).to_json(task / "grounding.json")
    res = CliRunner().invoke(main, ["style-pool", str(task), "--seeds", "1"])
    assert res.exit_code == 0, res.output
    assert "kept" in res.output
    d = json.loads((task / STYLE_POOL).read_text())
    assert d["provenance"]["total"] == 3 and len(d["provenance"]["per_style_ok"]) == 3
    assert d["provenance"]["grounding_sha256"] == file_sha256(task / "grounding.json")
    loaded = load_grounding(task, load_task(task))
    assert [loaded.episodes[i]["episode"] for i in loaded.style_pool] == d["episodes"]
