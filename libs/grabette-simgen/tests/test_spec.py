"""Task spec schema + registry tests."""
from pathlib import Path

import pydantic
import pytest
import yaml

import grabette_simgen
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"


def _write_variant(tmp_path: Path, mutate) -> Path:
    """Copy the red-cube YAML into tmp_path after applying `mutate` to the dict."""
    data = yaml.safe_load((RED_CUBE / "task.yaml").read_text())
    mutate(data)
    p = tmp_path / "task.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_load_red_cube_spec():
    spec = load_task(RED_CUBE)
    assert spec.objects["cube"].size == [0.025] * 3
    assert spec.objects["tray"].shape == "tray"
    assert spec.embodiments == ["floating", "openarm"]


def test_load_accepts_yaml_path():
    assert load_task(RED_CUBE / "task.yaml").name == "red_cube_green_tray"


def test_unknown_key_rejected(tmp_path):
    p = _write_variant(tmp_path, lambda d: d.update(objectz=d.pop("objects")))
    with pytest.raises(pydantic.ValidationError):
        load_task(p)


def test_unknown_skill_rejected(tmp_path):
    p = _write_variant(tmp_path, lambda d: d.update(solver=[{"teleport": {}}]))
    with pytest.raises(ValueError, match="unknown skill 'teleport'"):
        load_task(p)


def test_unknown_predicate_rejected(tmp_path):
    p = _write_variant(tmp_path, lambda d: d.update(success={"all": [{"nope": {}}]}))
    with pytest.raises(ValueError, match="unknown predicate 'nope'"):
        load_task(p)


def test_placement_requires_exactly_one_mode(tmp_path):
    def mutate(d):
        d["placement"]["cube"] = {"fixed": {"x": 0, "y": 0, "yaw_deg": 0},
                                  "from_grounding": "object_pose"}
    with pytest.raises(ValueError):
        load_task(_write_variant(tmp_path, mutate))


def test_plugin_registers_skill(tmp_path):
    from grabette_simgen.registry import SKILLS

    (tmp_path / "plugins.py").write_text(
        "from grabette_simgen.registry import register_skill\n"
        "@register_skill('wiggle')\n"
        "def wiggle(**kw):\n"
        "    return []\n"
    )
    p = _write_variant(tmp_path, lambda d: d.update(solver=[{"wiggle": {}}]))
    try:
        spec = load_task(p)
        assert list(spec.solver[0]) == ["wiggle"]
    finally:
        SKILLS.pop("wiggle", None)


def test_spec_hash_stable(tmp_path):
    a, b = load_task(RED_CUBE), load_task(RED_CUBE)
    assert a.spec_hash() == b.spec_hash()
    assert len(a.spec_hash()) == 12
    p = _write_variant(tmp_path,
                       lambda d: d["objects"]["cube"].update(size=[0.03, 0.03, 0.03]))
    assert load_task(p).spec_hash() != a.spec_hash()
