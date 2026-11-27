"""Scene sampling. Task 9 fills this in; for now only the SceneSample stub."""
from dataclasses import dataclass, field

import numpy as np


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
