"""Transition types from whichever lerobot the host provides.

lerobot 0.6.1 (PyPI) names the module `lerobot.lerobot_types`; the lerobot main revision pinned by
`policies/Pi05` still names it `lerobot.types`. chunkrel treats lerobot as host-provided (see
pyproject.toml), so it must import from both, or chunk-relative Pi0.5 jobs die at import.

:WARNING: This is a temporary fix while lerobot is not pinned to a consistent revision. To be removed once lerobot is pinned.
"""

from __future__ import annotations

try:
    from lerobot.lerobot_types import EnvTransition, TransitionKey
except ModuleNotFoundError:  # lerobot revisions before the rename (the Pi05 pin)
    from lerobot.types import EnvTransition, TransitionKey

__all__ = ["EnvTransition", "TransitionKey"]
