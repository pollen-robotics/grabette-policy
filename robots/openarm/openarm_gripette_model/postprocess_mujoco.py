#!/usr/bin/env python3
"""Post-process onshape-to-robot MuJoCo output for the OpenArm Gripette models.

Run this after every MJCF generation of any of the three models
(openarm_right, openarm_left, openarm_bimanual). It is idempotent, and it
gives the same robot.xml whether the export used the plain config.json or
config.json.mujoco (which bakes in the gains and collision classes itself).

Patches to robot.xml:
  1. Remove every body that carries its OWN free joint, except the model root
     -> onshape-to-robot turns an empty mate group into a free-floating body
        (seen on the Grabette left export: `camera_flex_l`); in a fixed-base
        arm such a body would fall away and collide.
  2. Set contype="2" conaffinity="1" on the collision geom class
     -> prevents self-collision between adjacent robot links
  3. Increase armature (0.005 -> 0.1) and arm actuator gains (kp 50 -> 500),
     finger actuators (<side>_proximal / <side>_distal) kp 120 (compliant grip)
     -> stiffer arm position tracking in simulation
  4. Add the Gripette camera `<side>_gripette_cam` at each side's camera site
     -> MuJoCo camera for offscreen rendering, exactly what
        gripette_sim.simulation._load_model would inject at load (site pose
        rotated 180 deg about x, fovy=130); with it in the file, the bimanual
        model renders from BOTH cameras, which the loader alone cannot do.

Patches to scene.xml:
  5. Add offwidth="1296" offheight="972" to <global> so offscreen rendering works

The robot.xml keeps the export's `meshdir="assets"`: the scenes include it
from other directories and gripette_sim's loader rewrites that meshdir to an
absolute path (an older version of this script stripped it, which the loader
no longer needs).

Usage (from this package directory):
    cp openarm_gripette_model/openarm_right/config.json.mujoco config.json   # or the export's
    uv run onshape-to-robot-mujoco openarm_right
    python postprocess_mujoco.py                 # all three models
    python postprocess_mujoco.py openarm_left    # one model
"""

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from openarm_gripette_model import names  # noqa: E402

PKG_DIR = Path(__file__).parent / "openarm_gripette_model"
MODELS = ("openarm_right", "openarm_left", "openarm_bimanual")
FINGER_KP = 120


def _quat_mul(a, b):
    """Hamilton product, (w, x, y, z), same as mujoco.mju_mulQuat."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _has_own_free_joint(body) -> bool:
    return any(j.tag == "freejoint" or (j.tag == "joint" and j.get("type") == "free")
               for j in body)


def _strays_and_root(root_el):
    """(root body, [stray bodies]) found by STRUCTURE, not file order.

    A stray is a body carrying its own free joint that is not the model root
    (onshape-to-robot turns an empty mate group into one; it can be nested in
    the root or a top-level sibling of it). The root is the ONE top-level
    body of <worldbody> left once the top-level strays (free joint, no hinge/
    slide joint anywhere below: an empty group, not a robot) are set aside.
    Anything else raises: guessing the root would silently keep a stray."""
    wb = root_el.find("worldbody")
    top = wb.findall("body")
    def is_robot(b):
        return any(j.get("type", "hinge") in ("hinge", "slide")
                   for j in b.iter("joint"))
    top_strays = [b for b in top if _has_own_free_joint(b) and not is_robot(b)]
    roots = [b for b in top if b not in top_strays]
    if len(roots) != 1:
        raise ValueError(f"expected exactly one model root under <worldbody>, got "
                         f"{[b.get('name') for b in roots]}")
    model_root = roots[0]
    nested = [b for b in model_root.iter("body")
              if b is not model_root and _has_own_free_joint(b)]
    return model_root, top_strays + nested


def remove_free_bodies(text: str) -> str:
    """Drop every <body> that holds its own free joint, except the model root
    (found by structure, see _strays_and_root), with its subtree and
    `<!-- Link -->` comment.

    The edit is textual (whole lines), so the rest of the file stays
    byte-identical; the result is then re-parsed and must hold exactly the
    original bodies minus the removed subtrees (raises otherwise, e.g. on a
    compact export with several tags on one line)."""
    tree = ET.fromstring(text.encode())
    model_root, strays = _strays_and_root(tree)
    if not strays:
        return text
    gone = {b.get("name") for s in strays for b in s.iter("body")}
    keep = {b.get("name") for b in tree.iter("body")} - gone
    out = text
    for name in {s.get("name") for s in strays}:
        m = re.search(rf'<body\b[^>]*\bname="{re.escape(name)}"[^>]*>', out)
        if m is None:          # nested in a stray already removed
            continue
        # its matching </body>: count nested body tags from there
        depth, end = 0, None
        for t in re.finditer(r'<body\b[^>]*?(/?)>|</body>', out[m.start():]):
            if t.group(0).startswith("</"):
                depth -= 1
            elif not t.group(1):
                depth += 1
            if depth == 0:
                end = m.start() + t.end()
                break
        line0 = out.rfind("\n", 0, m.start()) + 1
        comment = re.search(r'[ \t]*<!-- Link [^>]*-->\n[ \t]*$', out[:m.start()])
        if comment:
            line0 = comment.start()
        line1 = out.find("\n", end)
        out = out[:line0] + out[(line1 + 1 if line1 >= 0 else end):]
    after = ET.fromstring(out.encode())
    if {b.get("name") for b in after.iter("body")} != keep:
        raise ValueError("remove_free_bodies: the line-level edit removed more than the "
                         "stray bodies (several tags on one line?); fix by hand")
    return out


def camera_element(text: str, side: str):
    """The <camera> gripette_sim's loader would inject at `side`'s camera site,
    or None when the model has no such site."""
    site = re.search(rf'<site\b[^>]*\bname="{re.escape(names.camera_frame(side))}"[^>]*/>', text)
    if site is None:
        return None, None
    pos = re.search(r'pos="([^"]*)"', site.group(0))
    quat = re.search(r'quat="([^"]*)"', site.group(0))
    sq = np.array([float(v) for v in quat.group(1).split()]) if quat else np.array([1.0, 0, 0, 0])
    cq = _quat_mul(sq, np.array([0.0, 1.0, 0.0, 0.0]))   # 180 deg about x
    cam = (f'<camera name="{names.gripette_camera(side)}" '
           f'pos="{pos.group(1) if pos else "0 0 0"}" '
           f'quat="{cq[0]:.7g} {cq[1]:.7g} {cq[2]:.7g} {cq[3]:.7g}" fovy="130"/>')
    return site, cam


def patch_robot_xml(text: str) -> str:
    # 1. Stray free bodies (onshape-to-robot: empty mate groups)
    text = remove_free_bodies(text)

    # 2. Collision class filtering
    text = re.sub(r'(<default class="collision">\s*<geom group="3")(\s*/>)',
                  r'\1 contype="2" conaffinity="1"\2', text)

    # 3. Stiffer arm actuators, compliant fingers
    text = text.replace('<joint frictionloss="0.1" armature="0.005"/>',
                        '<joint frictionloss="0.1" armature="0.1"/>')
    text = text.replace('<position kp="50" ', '<position kp="500" ')
    for side in names.SIDES:
        for j in names.gripper_joints(side):
            text = re.sub(rf'(<position\b(?![^>]*\bkp=)[^>]*\bname="{j}"[^>]*?)(\s*/>)',
                          rf'\1 kp="{FINGER_KP}"\2', text)

    # 4. Gripette camera(s), one per side present in the model
    for side in names.SIDES:
        if f'name="{names.gripette_camera(side)}"' in text:
            continue
        site, cam = camera_element(text, side)
        if site is None:
            continue
        indent = re.search(r'[ \t]*$', text[:site.start()]).group(0)
        text = (text[:site.end()]
                + f"\n{indent}<!-- Gripette camera: the {names.camera_frame(side)} site rotated "
                  f"180 deg about x (MuJoCo cameras look along -z), fovy=130 (fisheye in post) -->"
                + f"\n{indent}{cam}" + text[site.end():])
    return text


def patch_scene_xml(text: str) -> str:
    # 5. Add offwidth/offheight to <global> tag (for offscreen rendering)
    if "offwidth" not in text:
        text = re.sub(r'(<global\b[^/]*?)(\s*/?>)', r'\1 offwidth="1296" offheight="972"\2',
                      text, count=1)
    return text


def _patch_file(path: Path, fn) -> None:
    if not path.exists():
        print(f"{path} not found - skipping")
        return
    text = path.read_text()
    new = fn(text)
    if new != text:
        path.write_text(new)
        print(f"Patched {path.parent.name}/{path.name}")
    else:
        print(f"No changes in {path.parent.name}/{path.name}")


def main(models=MODELS):
    for model in models:
        _patch_file(PKG_DIR / model / "robot.xml", patch_robot_xml)
        _patch_file(PKG_DIR / model / "scene.xml", patch_scene_xml)


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
