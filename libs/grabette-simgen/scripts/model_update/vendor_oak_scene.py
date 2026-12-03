"""S1 (#42) ruling 3: vendor the OAK-era floating Grabette scene as the "oak_l" rig's scene.

The "oak_l" rig (OAK-D recordings, groundings written before rigs existed) used
openarm_gripette_simu/scenes/grabette_grasp.xml, rooted at the OAK-era URDF's oak_l site. N2
regenerated that scene from the new r_grabette export, rooted at P: it is no longer the oak_l
frame. This copies the OAK-era scene (git rev OLD_REV, + its 37 meshes) into
grabette_simgen/assets/grabette_right_oak_l/, geometry unchanged, with ONLY its model names
renamed to simgen's registry spelling (grabette_simgen.names), so simgen code looks up one set of
names in every floating scene. tests/test_rig.py checks the compiled model equals the original
one up to those names.

Usage: python vendor_oak_scene.py OLD_SCENE_XML OLD_MESH_DIR
"""
import re
import shutil
import sys
from pathlib import Path

from grabette_simgen import names

OUT = Path(__file__).resolve().parents[2] / "grabette_simgen" / "assets" / "grabette_right_oak_l"
# old scene name -> registry name; attribute values only (name / joint / body1 ... references)
RENAME = {
    "grip_r": names.GRIP, "proximal_bend_r": names.PROXIMAL_BEND, "distal_r": names.DISTAL_LINK,
    "proximal": names.PROXIMAL, "distal": names.DISTAL,
    "thumb_tip": names.THUMB_TIP, "gripper_center": names.GRIPPER_CENTER, "finger_tip": names.FINGER_TIP,
    "gripette_cam": names.WRIST_CAMERA,
}
ATTRS = ("name", "joint", "body", "body1", "body2", "site", "camera")


def rename(xml: str) -> str:
    def sub(m):
        attr, val = m.group(1), m.group(2)
        return f'{attr}="{RENAME.get(val, val)}"'
    return re.sub(r'\b(' + "|".join(ATTRS) + r')="([^"]*)"', sub, xml)


def main():
    scene, meshes = Path(sys.argv[1]), Path(sys.argv[2])
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "meshes").mkdir(parents=True)
    for f in sorted(meshes.glob("*.stl")):
        shutil.copy2(f, OUT / "meshes" / f.name)
    xml = scene.read_text().replace('meshdir="assets/grabette_right"', 'meshdir="meshes"', 1)
    header = ("<!-- VENDORED (S1, #42) from openarm_gripette_simu/scenes/grabette_grasp.xml at 8dc1b4f "
              "(OAK-era, rooted at oak_l): geometry unchanged, model names renamed to "
              "grabette_simgen.names (scripts/model_update/vendor_oak_scene.py). Do not edit. -->\n")
    (OUT / "grabette_grasp.xml").write_text(header + rename(xml))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
