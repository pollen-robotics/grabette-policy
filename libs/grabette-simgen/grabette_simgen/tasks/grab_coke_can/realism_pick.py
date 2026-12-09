"""`simgen realism build` for grab_coke_can: no engine change.

realism_build._footprint_corners knows boxes and trays only and raises TypeError on the can
(a cylinder) when it collects the object footprints that bound the table extent. This script
runs the engine's CLI with that one function extended at runtime: a cylinder's footprint is
its bounding square prism (2r x 2r x height). The calibration renders already skip
non-box / non-tray objects, so the can colour is not measured (task.yaml's rgba is used),
and the cloth mosaic does not mask the can (red blobs are masked only for box / tray objects).

Usage: MUJOCO_GL=cgl python realism_pick.py TASK_DIR [simgen realism build options]
"""
import math
import sys

import numpy as np

from grabette_simgen import realism_build as RB
from grabette_simgen.spec import CylinderSpec

_corners = RB._footprint_corners


def footprint_corners(ospec, pose) -> np.ndarray:
    if not isinstance(ospec, CylinderSpec):
        return _corners(ospec, pose)
    r, h = ospec.radius, ospec.height
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(sx * r, sy * r, z) for z in (0.0, h) for sx in (-1, 1) for sy in (-1, 1)]
    return np.array([(x + c * px - s * py, y + s * px + c * py, pz) for px, py, pz in pts])


if __name__ == "__main__":
    RB._footprint_corners = footprint_corners
    from grabette_simgen.cli import main
    sys.argv = ["simgen", "realism", "build", *sys.argv[1:]]
    main()
