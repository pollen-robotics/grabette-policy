"""Success predicates. Stubs for now: later tasks replace the bodies."""
from .registry import register_predicate


def _stub(name: str):
    def fn(*args, **kwargs):
        raise NotImplementedError(f"predicate '{name}' not implemented yet")
    fn.__name__ = name
    return fn


for _name in ("inside", "released", "settled", "lifted", "on_top", "grasped"):
    register_predicate(_name)(_stub(_name))
