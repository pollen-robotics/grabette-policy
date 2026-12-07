"""THE control frame offset: the data pose frame P in the left depth camera.

The policy, the SLAM data and the arm servers all speak about ONE frame, the
data pose frame P. It is not a model frame: it is `names.depth_camera_frame(side)`
(the Orbbec left eye, `<side>_dcam_left`, a site/frame of the model) composed
with a fixed offset,

    T_world_P = T_world_dcamleft @ T_dcamleft_P.

The offset is an OPTIONAL PER-DEVICE HAND-EYE CALIBRATION FILE (JSON, `calibration/`),
never a number in code. This module is the ONE place that reads it (issue #42
N2, D1). The kinematics applies it (openarm_gripette_simu.kinematics ->
ArmSpec.control_offset), so the sim server, the real server and every IK / FK
on the control frame use it; nothing else may re-derive it. Plain Python, no
numpy: this package has no dependencies.

Default files (DEFAULT_FILES):
  right: the one measured Grabette (grabette-6867809a, ChArUco hand-eye
         2026-11-28), assumed for the Gripette. Since 2026-12-07 the models'
         dcam frames sit at the measured optical depth (dcam_depth.py), so the
         file holds only the lateral part and the rotation (z = 0).
  left:  none -> IDENTITY, NOT CALIBRATED (one warning): l_control is the bare
         (depth-corrected) l_dcam_left until a left rig is calibrated.
Measure each Gripette on the arm (ChArUco) and pass its own file
(grpc_server_real --camera_calib PATH; "none" = identity). Without a file (none
for the side, or the default absent) the offset is identity with a warning; an
EXPLICIT path that is missing or invalid raises.
"""

import json
import logging
import math
from pathlib import Path

from . import names

log = logging.getLogger(__name__)

CALIBRATION_DIR = Path(__file__).parent / "calibration"
DEFAULT_FILES = {
    "r": CALIBRATION_DIR / "hand_eye_grabette-6867809a_2026-11-28.json",
    "l": None,                      # NOT CALIBRATED: identity
}
CALIBRATED = {s: f is not None for s, f in DEFAULT_FILES.items()}
NONE = "none"                       # explicit identity (no calibration)
# The model frames a calibration must be expressed in: the FIRST word of its
# "model" field. Since D1 (2026-12-07) the dcam eyes sit 13.240 mm further
# back along their optical axis than in the 2026-12-03 export, under the SAME
# frame names, so a file measured in the 2026-12-03 frames would count that
# depth twice. Such a file is refused, never reinterpreted.
MODEL_FRAMES = "2026-12-07-dcam-depth"
_REQUIRED = ("format", "device", "date", "method", "side", "parent_frame",
             "model", "t_mm", "rotvec_deg")


def load_calibration(path) -> dict:
    """Read and validate one hand-eye calibration file; raises ValueError."""
    path = Path(path)
    try:
        cal = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"hand-eye calibration {path}: cannot read ({e})") from e
    missing = [k for k in _REQUIRED if k not in cal]
    if missing:
        raise ValueError(f"hand-eye calibration {path}: missing {missing}")
    if cal["format"] != 1:
        raise ValueError(f"hand-eye calibration {path}: unsupported format {cal['format']!r}")
    model = cal["model"].split()[0] if isinstance(cal["model"], str) and cal["model"].split() else None
    if model != MODEL_FRAMES:
        msg = (f"hand-eye calibration {path}: model {cal['model']!r} is not {MODEL_FRAMES!r}, the "
               f"frames this package's dcam_left is in")
        if model is not None and model.startswith("2026-12-03"):
            # The only other generation this package knows: the exact conversion.
            msg += (f". A file measured in the 2026-12-03 frames converts exactly: t_mm z += 13.240 "
                    f"(the eye moved -13.240 mm along its own z; rotation unchanged), then set "
                    f"model to {MODEL_FRAMES!r}")
        else:
            msg += "; re-measure (or convert) it in those frames"
        raise ValueError(msg)
    side = cal["side"]
    if side not in names.SIDES or cal["parent_frame"] != names.depth_camera_frame(side):
        raise ValueError(f"hand-eye calibration {path}: parent_frame {cal['parent_frame']!r} "
                         f"is not the {side!r} depth camera frame")
    for k in ("t_mm", "rotvec_deg"):
        v = cal[k]
        if not (isinstance(v, list) and len(v) == 3
                and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)):
            raise ValueError(f"hand-eye calibration {path}: {k} must be 3 finite numbers")
    return cal


def offset_mm_deg(side: str, calib=None):
    """(t_mm, rotvec_deg) of P in `side`'s dcam_left frame.

    calib: None = the side's default file, if it exists; a path = that file
    (must exist and be valid: a typo never silently becomes identity; its side
    must match); "none" = identity. The file is OPTIONAL: with no file (no
    default for the side, the default absent from an install, or "none") the
    control frame is the bare depth-corrected dcam_left, with one warning."""
    if side not in names.SIDES:
        raise ValueError(f"side must be one of {names.SIDES}, got {side!r}")
    path = DEFAULT_FILES[side] if calib is None else calib
    if calib is None and path is not None and not Path(path).exists():
        path = None                                  # default absent: optional
    if path is None or str(path) == NONE:
        log.warning("no hand-eye calibration for %s: using %s", side,
                    names.depth_camera_frame(side))
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    cal = load_calibration(path)
    if cal["side"] != side:
        raise ValueError(f"hand-eye calibration {path} is for side {cal['side']!r}, not {side!r}")
    return tuple(float(v) for v in cal["t_mm"]), tuple(float(v) for v in cal["rotvec_deg"])


def offset_matrix(side: str, calib=None):
    """4x4 T_dcamleft_P (metres), as nested lists (Rodrigues' formula)."""
    t_mm, rv_deg = offset_mm_deg(side, calib)
    rv = [math.radians(v) for v in rv_deg]
    th = math.sqrt(sum(v * v for v in rv))
    R = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    if th > 0.0:
        kx, ky, kz = (v / th for v in rv)
        K = [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]]
        K2 = [[sum(K[i][k] * K[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        s, c = math.sin(th), 1.0 - math.cos(th)
        R = [[R[i][j] + s * K[i][j] + c * K2[i][j] for j in range(3)] for i in range(3)]
    return [[*R[0], t_mm[0] * 1e-3], [*R[1], t_mm[1] * 1e-3],
            [*R[2], t_mm[2] * 1e-3], [0.0, 0.0, 0.0, 1.0]]
