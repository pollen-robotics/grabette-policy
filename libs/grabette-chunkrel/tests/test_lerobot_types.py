"""The transition types resolve under both lerobot module layouts (0.6.1 and the Pi05 pin)."""

import importlib
import sys
import types

import pytest

pytest.importorskip("lerobot")

import grabette_chunkrel._lerobot_types as shim  # noqa: E402


@pytest.mark.parametrize("present,missing", [("lerobot.lerobot_types", "lerobot.types"),
                                             ("lerobot.types", "lerobot.lerobot_types")])
def test_shim_imports_either_layout(monkeypatch, present, missing):
    fake = types.ModuleType(present)
    fake.EnvTransition, fake.TransitionKey = object(), object()
    monkeypatch.setitem(sys.modules, present, fake)
    monkeypatch.setitem(sys.modules, missing, None)    # import of `missing` raises ModuleNotFoundError
    try:
        importlib.reload(shim)
        assert shim.EnvTransition is fake.EnvTransition and shim.TransitionKey is fake.TransitionKey
    finally:
        monkeypatch.undo()
        importlib.reload(shim)                         # restore the real types for the other tests
