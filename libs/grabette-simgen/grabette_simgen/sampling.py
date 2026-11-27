"""Scene sampling.

Task 9 replaces `sample_scene` with grounding-driven sampling. Until then it is
an INTERIM sampler: `fixed` placements are jittered (so `solve` sees varied
scenes), `uniform` ones are drawn from their ranges, and the start pose is a
constant default.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .skills import gripper_R

# Interim jitter around `fixed` placements.
FIXED_JITTER_XY = 0.03                  # +/- metres
FIXED_JITTER_YAW = math.radians(30.0)   # +/- radians
# Default start: oak_l above the L origin (L's origin is the table point below
# the start camera), looking along +x, pitched 45 deg down.
DEFAULT_TABLE_H0 = 0.25
DEFAULT_START_TILT = math.radians(45.0)


@dataclass
class SceneSample:
    """One sampled scene, everything expressed in the level frame L.

    poses: object name -> (x, y, yaw) in L (yaw in radians); objects rest on
        the table (z = 0 in L).
    start_T_L: (4,4) start oak_l pose in L.
    table_h0: start oak_l height above the table, metres.
    """
    poses: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    start_T_L: np.ndarray = field(default_factory=lambda: np.eye(4))
    table_h0: float = 0.2


def default_start_T_L(table_h0: float = DEFAULT_TABLE_H0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = gripper_R(0.0, DEFAULT_START_TILT)
    T[2, 3] = table_h0
    return T


def sample_scene(spec, grounding, rng: np.random.Generator) -> SceneSample:
    """INTERIM (until Task 9): jittered fixed / uniform placements, default start pose."""
    if grounding is not None:
        raise NotImplementedError("grounded scene sampling comes in Task 9")
    poses = {}
    for name in spec.objects:
        p = spec.placement[name]
        if p.fixed is not None:
            f = p.fixed
            poses[name] = (f.x + float(rng.uniform(-FIXED_JITTER_XY, FIXED_JITTER_XY)),
                           f.y + float(rng.uniform(-FIXED_JITTER_XY, FIXED_JITTER_XY)),
                           math.radians(f.yaw_deg)
                           + float(rng.uniform(-FIXED_JITTER_YAW, FIXED_JITTER_YAW)))
        elif p.uniform is not None:
            u = p.uniform
            poses[name] = (float(rng.uniform(*u.x)), float(rng.uniform(*u.y)),
                           math.radians(float(rng.uniform(*u.yaw_deg))))
        else:
            raise NotImplementedError(
                f"placement of '{name}': from_grounding needs grounded sampling (Task 9)")
    return SceneSample(poses=poses, start_T_L=default_start_T_L(), table_h0=DEFAULT_TABLE_H0)
