"""Solver skills and the timed waypoint plan they produce.

`pick` / `place` are stubs for now: later tasks replace the bodies.
"""
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .registry import register_skill

Grip = Literal["open", "close", "hold"]


@dataclass
class Waypoint:
    """Timed gripper target. `T_L` is the (4,4) oak_l pose in the level frame L;
    `grip` is the gripper command from this waypoint on ("hold" = keep the previous one)."""
    t: float
    T_L: np.ndarray
    grip: Grip


@dataclass
class Plan:
    """Waypoints sorted by time. Pose is interpolated (lerp + slerp), grip is a step function."""
    waypoints: list[Waypoint]

    @property
    def duration(self) -> float:
        return self.waypoints[-1].t

    def sample(self, t: float) -> tuple[np.ndarray, Grip]:
        """(T_L (4,4), grip) at time t; clamped to the first / last waypoint outside the plan."""
        wps = self.waypoints
        if t <= wps[0].t:
            return np.array(wps[0].T_L, dtype=float), wps[0].grip
        if t >= wps[-1].t:
            return np.array(wps[-1].T_L, dtype=float), wps[-1].grip
        i = int(np.searchsorted([w.t for w in wps], t, side="right")) - 1
        a, b = wps[i], wps[i + 1]
        s = (t - a.t) / (b.t - a.t)
        Ta, Tb = np.asarray(a.T_L, dtype=float), np.asarray(b.T_L, dtype=float)
        T = np.eye(4)
        T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
        rots = Rotation.from_matrix(np.stack([Ta[:3, :3], Tb[:3, :3]]))
        T[:3, :3] = Slerp([0.0, 1.0], rots)(s).as_matrix()
        return T, a.grip


@register_skill("pick")
def pick(**params):
    raise NotImplementedError("pick skill not implemented yet")


@register_skill("place")
def place(**params):
    raise NotImplementedError("place skill not implemented yet")
