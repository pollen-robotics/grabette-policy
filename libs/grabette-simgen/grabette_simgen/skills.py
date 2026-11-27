"""Solver skills. Stubs for now: later tasks replace the bodies."""
from .registry import register_skill


@register_skill("pick")
def pick(**params):
    raise NotImplementedError("pick skill not implemented yet")


@register_skill("place")
def place(**params):
    raise NotImplementedError("place skill not implemented yet")
