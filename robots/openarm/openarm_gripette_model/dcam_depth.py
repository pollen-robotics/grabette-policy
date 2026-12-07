#!/usr/bin/env python3
"""Move the Orbbec eye frames (`<side>_dcam_left`, `<side>_dcam_right`) back
along their own optical axis by a measured depth, in a URDF and an MJCF.

Why (user decision 2026-12-07, issue #42 D1): in the Onshape exports the
position of the dcam frames ALONG the optical axis is a CAD guess. The ChArUco
hand-eye of a right Grabette measured the camera's real origin (the data pose
frame P) at z = -13.240 mm in r_dcam_left. That axial part is moved into the
models here, by hand, until it is moved into Onshape:

    new_frame = old_frame . Trans(0, 0, -depth)     (orientation unchanged)

for BOTH eyes of EVERY side the model has (a side is present when its
`<side>_camera` frame is). The left side gets the same depth: same camera
model, but no left rig has been calibrated (uncalibrated otherwise). The
lateral part and the rotation of P stay a calibration offset in code
(openarm_gripette_model/control_frame.py).

Each file is moved in its OWN rotation representation (URDF rpy, MJCF quat
normalised as MuJoCo does), so old_frame . T_old == new_frame . T_new holds to
float precision for the file that is read: P does not move. The new origin is
written with 12 significant digits; untouched components keep their text.

Guards:
  * idempotence: each moved frame gets a `dcam_depth.py:` comment (with the old
    origin); a file that already has one is refused, so the depth can never be
    applied twice;
  * a side whose camera frame exists but whose dcam_left / dcam_right is
    missing (or present twice) is refused, as is a file with no side at all;
  * an export folder is checked completely before anything is written.

Usage (re-apply after every Onshape re-export, on a COPY of the export):
    python dcam_depth.py EXPORT_DIR [--depth 0.013240]
EXPORT_DIR holds `<model>/urdf/robot.urdf` and/or `<model>/mjcf/robot.xml`
(e.g. onshape_exports/2026-12-07-dcam-depth, copied from 2026-12-03), or is a
single model folder, or a single robot.urdf / robot.xml. Edits in place.
"""

import argparse
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from openarm_gripette_model import names  # noqa: E402

DEPTH_M = 0.013240          # hand-eye 2026-12-07: P at z = -13.240 mm in r_dcam_left
MARKER = "dcam_depth.py:"


def eye_frames(side: str) -> tuple[str, str]:
    """(dcam_left, dcam_right) of `side`, from the registry."""
    left = names.depth_camera_frame(side)
    right = next(f for f in names.frames(side) if f.endswith("_dcam_right"))
    return left, right


def _fmt(x: float) -> str:
    s = f"{x:.12g}"
    return "0" if s == "-0" else s


def _new_origin(old_tokens, z_axis, depth):
    """Origin moved by -depth along z_axis; a component the move does not
    change keeps its original text."""
    out = []
    for tok, a in zip(old_tokens, z_axis):
        d = -depth * a
        out.append(tok if d == 0.0 else _fmt(float(tok) + d))
    return " ".join(out)


def _comment(depth, old):
    return (f"<!-- {MARKER} origin moved {-depth * 1e3:.3f} mm along this frame's own z "
            f"(optical axis; measured depth, hand-eye 2026-12-07); was \"{old}\" -->")


def _sides_present(text: str, attr_re: str):
    return [s for s in names.SIDES
            if re.search(attr_re.format(re.escape(names.camera_frame(s))), text)]


def _refuse_twice(text: str, path):
    if MARKER in text:
        raise ValueError(f"{path}: dcam depth already applied ({MARKER!r} found); "
                         "start again from the raw export")


def _rpy_z_axis(rpy):
    """z axis of the URDF fixed-axis rpy rotation R = Rz(y) Ry(p) Rx(r)."""
    r, p, y = rpy
    return (math.cos(y) * math.sin(p) * math.cos(r) + math.sin(y) * math.sin(r),
            math.sin(y) * math.sin(p) * math.cos(r) - math.cos(y) * math.sin(r),
            math.cos(p) * math.cos(r))


def _quat_z_axis(q):
    """z axis of the (w, x, y, z) quaternion, normalised as MuJoCo does."""
    n = math.sqrt(sum(v * v for v in q))
    w, x, y, z = (v / n for v in q)
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))


def apply_urdf(text: str, depth: float = DEPTH_M, path="robot.urdf") -> str:
    """Move every dcam frame's fixed-joint origin (the joint whose child is
    the frame link)."""
    _refuse_twice(text, path)
    sides = _sides_present(text, r'<link\s+name="{}"')
    if not sides:
        raise ValueError(f"{path}: no side found (no <side>_camera frame)")
    for side in sides:
        for frame in eye_frames(side):
            joints = [m for m in re.finditer(r'[ \t]*<joint\b[^>]*>.*?</joint>', text, re.S)
                      if re.search(rf'<child\s+link="{re.escape(frame)}"\s*/>', m.group(0))]
            if len(joints) != 1:
                raise ValueError(f"{path}: frame {frame!r}: expected one fixed joint, "
                                 f"found {len(joints)}")
            j = joints[0]
            o = re.search(r'<origin\s+xyz="([^"]*)"\s+rpy="([^"]*)"\s*/>', j.group(0))
            if o is None:
                raise ValueError(f"{path}: frame {frame!r}: joint has no <origin xyz rpy>")
            old_xyz = o.group(1).split()
            z = _rpy_z_axis([float(v) for v in o.group(2).split()])
            new_xyz = _new_origin(old_xyz, z, depth)
            start = j.start() + o.start(1)
            indent = re.match(r'[ \t]*', j.group(0)).group(0)
            text = (text[:j.start()] + indent + _comment(depth, o.group(1)) + "\n"
                    + text[j.start():start] + new_xyz + text[j.start() + o.end(1):])
    return text


def apply_mjcf(text: str, depth: float = DEPTH_M, path="robot.xml") -> str:
    """Move every dcam site's pos."""
    _refuse_twice(text, path)
    sides = _sides_present(text, r'<site\b[^>]*\bname="{}"')
    if not sides:
        raise ValueError(f"{path}: no side found (no <side>_camera site)")
    for side in sides:
        for frame in eye_frames(side):
            sites = list(re.finditer(rf'[ \t]*<site\b[^>]*\bname="{re.escape(frame)}"[^>]*/>', text))
            if len(sites) != 1:
                raise ValueError(f"{path}: frame {frame!r}: expected one site, found {len(sites)}")
            s = sites[0]
            el = s.group(0)
            if re.search(r'\b(euler|axisangle|xyaxes|zaxis)=', el):
                raise ValueError(f"{path}: site {frame!r}: only quat orientations are handled")
            pos = re.search(r'\bpos="([^"]*)"', el)
            quat = re.search(r'\bquat="([^"]*)"', el)
            old_pos = pos.group(1) if pos else "0 0 0"
            z = _quat_z_axis([float(v) for v in quat.group(1).split()]) if quat else (0, 0, 1)
            new_pos = _new_origin(old_pos.split(), z, depth)
            new_el = (el[:pos.start(1)] + new_pos + el[pos.end(1):] if pos else
                      el.replace("<site", f'<site pos="{new_pos}"', 1))
            indent = re.match(r'[ \t]*', el).group(0)
            text = (text[:s.start()] + indent + _comment(depth, old_pos) + "\n"
                    + new_el + text[s.end():])
    return text


def _targets(path: Path):
    if path.is_file():
        return [path]
    found = sorted([*path.rglob("robot.urdf"), *path.rglob("robot.xml")])
    if not found:
        raise ValueError(f"{path}: no robot.urdf / robot.xml below it")
    return found


def apply(path, depth: float = DEPTH_M):
    """Apply to a file, a model folder or an export folder (in place). Every
    file is computed first; nothing is written if any one is refused."""
    new = {}
    for f in _targets(Path(path)):
        fn = apply_urdf if f.suffix == ".urdf" else apply_mjcf
        new[f] = fn(f.read_text(), depth, f)
    for f, text in new.items():
        f.write_text(text)
        print(f"moved dcam frames by {-depth * 1e3:.3f} mm along own z: {f}")
    return list(new)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", type=Path, help="export folder, model folder or one file")
    ap.add_argument("--depth", type=float, default=DEPTH_M,
                    help="metres to move back along each eye's own z (default %(default)s)")
    a = ap.parse_args()
    apply(a.path, a.depth)
