"""Name -> callable registries for skills, predicates and shapes.

The task spec refers to these by name; `plugins.py` next to a task.yaml may add
more at load time. The spec validator rejects names that are not registered.
"""
from collections.abc import Callable

SKILLS: dict[str, Callable] = {}
PREDICATES: dict[str, Callable] = {}
SHAPES: dict[str, Callable] = {}


def _make_decorator(table: dict[str, Callable]):
    def register(name: str):
        def deco(fn: Callable) -> Callable:
            table[name] = fn
            return fn
        return deco
    return register


register_skill = _make_decorator(SKILLS)
register_predicate = _make_decorator(PREDICATES)
register_shape = _make_decorator(SHAPES)
