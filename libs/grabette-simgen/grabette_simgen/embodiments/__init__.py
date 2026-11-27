"""Embodiments, imported lazily (floating: Task 5, openarm: Task 12)."""
import importlib

from .base import Embodiment

__all__ = ["Embodiment", "get_embodiment"]

# name -> (module, factory attribute)
_EMBODIMENTS = {
    "floating": ("grabette_simgen.embodiments.floating", "FloatingGripette"),
    "openarm": ("grabette_simgen.embodiments.openarm", "OpenArmEmbodiment"),
}


def get_embodiment(name: str, **kwargs) -> Embodiment:
    """Instance of embodiment `name`; kwargs go to its constructor (floating: `rig`)."""
    if name not in _EMBODIMENTS:
        raise KeyError(f"unknown embodiment '{name}' (known: {sorted(_EMBODIMENTS)})")
    module, cls = _EMBODIMENTS[name]
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name != module:
            raise
        raise NotImplementedError(f"embodiment '{name}' is not implemented yet") from e
    return getattr(mod, cls)(**kwargs)
