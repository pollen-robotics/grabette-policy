"""S1 (#42) ruling 2: record the new export's hull source meshes as equivalent sources.

The CoACD hulls are kept (no re-decomposition: identical collision geometry, so the floating
replay stays identical). For each hull mesh whose new STL differs in bytes from the one the hulls
were decomposed from, hulls.json gets `equivalent_sources[<new sha256>] = {export, max / p99
vertex distance mm}` (measured by hull_mesh_distance.py, in the body frame), which
gen_floating_scene.load_hulls accepts. Idempotent.

Usage: python hulls_equivalent.py OLD_SCENE_XML NEW_ROBOT_XML NEW_ASSETS_DIR EXPORT_LABEL
"""
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hull_mesh_distance import HULL_MESHES, body_frame_verts  # noqa: E402

HULLS = Path(__file__).resolve().parents[2] / "grabette_simgen" / "assets" / "collision_hulls" / "hulls.json"
MAX_MM = 0.2          # refuse an "equivalent" mesh farther than this from the decomposed one


def main():
    old = mujoco.MjModel.from_xml_path(sys.argv[1])
    new = mujoco.MjModel.from_xml_path(sys.argv[2])
    assets, label = Path(sys.argv[3]), sys.argv[4]
    d = json.loads(HULLS.read_text())
    for mesh in HULL_MESHES:
        e = d["meshes"][mesh]
        sha = hashlib.sha256((assets / f"{mesh}.stl").read_bytes()).hexdigest()
        if sha == e["source_sha256"]:
            print(mesh, "same file")
            continue
        a, b = body_frame_verts(old, mesh), body_frame_verts(new, mesh)
        dist = np.concatenate([cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]]) * 1e3
        if dist.max() > MAX_MM:
            raise SystemExit(f"{mesh}: {dist.max():.3f} mm from the decomposed mesh: re-decompose")
        e.setdefault("equivalent_sources", {})[sha] = {
            "export": label, "max_vertex_distance_mm": round(float(dist.max()), 4),
            "p99_vertex_distance_mm": round(float(np.percentile(dist, 99)), 4)}
        print(mesh, e["equivalent_sources"][sha])
    d["equivalent_sources_note"] = ("#42 S1: a re-tessellated export of the same CAD part; the hulls were "
                                    "kept, the distance is vertex to nearest vertex in the body frame "
                                    "(scripts/model_update/hulls_equivalent.py)")
    HULLS.write_text(json.dumps(d, indent=1) + "\n")


if __name__ == "__main__":
    main()
