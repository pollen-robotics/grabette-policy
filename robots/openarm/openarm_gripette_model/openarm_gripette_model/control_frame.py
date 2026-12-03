"""THE control frame offset: the data pose frame P in the left depth camera.

The policy, the SLAM data and the arm servers all speak about ONE frame, the
data pose frame P. It is not a model frame: it is `names.control_frame(side)`
(the Orbbec left eye, `<side>_dcam_left`, a site/frame of the model) composed
with the fixed offset below,

    T_world_P = T_world_dcamleft @ T_dcamleft_P.

This module is the ONE place that offset lives (issue #42 / task N2). The
kinematics applies it (openarm_gripette_simu.kinematics -> ArmSpec
.control_offset), so the sim server, the real server and every IK / FK on the
control frame use it; nothing else may re-derive it. Plain numbers, no numpy:
this package has no dependencies.

Right (provenance): ChArUco hand-eye of the Grabette rig, 2026-11-28
(grabette_simgen assets/rig_corrections.json "dcam_left", Task 21), expressed
in the 2026-12-03 export's r_dcam_left (the Orbbec left eye at the Grabette
lens opening; same offset on the Grabette and on the Gripette, user decision
2026-12-03). Checked against the hand-edited oak_l of branch
fix/gripette-control-frame-orbbec (975de17), both in r_link7:
0.0004 mm / 0.0006 deg (test_control_frame_P.py).

Left: IDENTITY, NOT CALIBRATED. No left rig has been calibrated yet; the left
control frame is the bare l_dcam_left until then.
"""

# side -> (translation in mm, rotation vector in deg), both in dcam_left axes.
_OFFSETS = {
    "r": ((0.451, -3.579, -13.240), (-1.164, -0.593, -0.872)),
    "l": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),   # NOT CALIBRATED: identity
}
CALIBRATED = {"r": True, "l": False}


def offset_mm_deg(side: str):
    """(t_mm, rotvec_deg) of P in `side`'s dcam_left frame."""
    if side not in _OFFSETS:
        raise ValueError(f"side must be one of {tuple(_OFFSETS)}, got {side!r}")
    return _OFFSETS[side]


def offset_matrix(side: str):
    """4x4 T_dcamleft_P (metres), as nested lists (Rodrigues' formula)."""
    import math
    t_mm, rv_deg = offset_mm_deg(side)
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
