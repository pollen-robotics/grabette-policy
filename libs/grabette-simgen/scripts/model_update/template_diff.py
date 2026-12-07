"""S1 (#42) ruling 3: the non-gripper parts of the floating-scene TEMPLATE, old vs new.

gen_floating_scene.py splices the gripper into openarm_gripette_simu/scenes/grabette_grasp.xml and
keeps everything else (options, defaults, visual, textures/materials, table, cube, lights, mocap,
weld, actuators). N2 regenerated that scene; this prints every difference outside the
`grabette_root` body and the gripper's mesh/material assets, canonically (attribute order and
whitespace ignored, comments dropped).

Usage: python template_diff.py OLD.xml NEW.xml
"""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET


def canon(path):
    """path: a file, or REV:PATH read with `git show` (cwd = the repo)."""
    if ":" in path:
        import subprocess
        text = subprocess.run(["git", "show", path], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parents[4]).stdout
    else:
        text = Path(path).read_text()
    root = ET.fromstring(text)
    wb = root.find("worldbody")
    for b in list(wb):
        if b.tag == "body" and b.get("name") == "grabette_root":
            wb.remove(b)
    asset = root.find("asset")
    for el in list(asset):        # the gripper's own meshes / materials (regenerated anyway)
        if el.tag == "mesh" or (el.tag == "material" and el.get("name", "").endswith("_material")):
            asset.remove(el)
    root.attrib.pop("model", None)
    lines = []

    def walk(el, path):
        p = f"{path}/{el.tag}" + (f"[{el.get('name')}]" if el.get("name") else "")
        lines.append(p + " " + " ".join(f"{k}={v}" for k, v in sorted(el.attrib.items())))
        for c in el:
            walk(c, p)
    walk(root, "")
    return lines


def main():
    a, b = canon(sys.argv[1]), canon(sys.argv[2])
    sa, sb = set(a), set(b)
    only_a = [x for x in a if x not in sb]
    only_b = [x for x in b if x not in sa]
    print(f"{len(a)} / {len(b)} elements; old only {len(only_a)}, new only {len(only_b)}")
    for x in only_a:
        print("-", x)
    for x in only_b:
        print("+", x)


if __name__ == "__main__":
    main()
