"""S1 (#42): how far the new export's hull source meshes are from the ones the hulls were made of.

The CoACD hulls (assets/collision_hulls) were decomposed from the aruco-cube-frame export's
meshes; the 2026-12-03 export re-tessellates 5 of the 7 hull source meshes (G1: Hausdorff
<= 0.12 mm). The hulls are kept (S1 ruling 2); this measures, per hull mesh, the symmetric
vertex-to-nearest-vertex distance (max and p99, mm) between the old mesh (as placed in its body by
the OLD floating scene) and the new one (as placed by the new robot.xml), in the body frame.
Vertex-to-vertex distances bound the surface distance from above. Prints JSON {mesh: {...}}.

Usage: python hull_mesh_distance.py OLD_SCENE_XML NEW_ROBOT_XML NEW_ASSETS_DIR
"""
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

HULL_MESHES = ("proximal_bend_r", "proximal_shell_r", "distal_r", "pivot_bot_r", "grip_r",
               "grip_soft_tip_r", "distal_soft_tip")


def body_frame_verts(m, mesh):
    """Vertices of the visual geom using `mesh`, in its body frame."""
    gs = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
          and m.mesh(m.geom_dataid[g]).name == mesh and m.geom_contype[g] == 0]
    assert len(gs) == 1, (mesh, gs)
    g = gs[0]
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    return v @ R.reshape(3, 3).T + m.geom_pos[g]


def main():
    old = mujoco.MjModel.from_xml_path(sys.argv[1])
    new = mujoco.MjModel.from_xml_path(sys.argv[2])
    assets = Path(sys.argv[3])
    out = {}
    for mesh in HULL_MESHES:
        a, b = body_frame_verts(old, mesh), body_frame_verts(new, mesh)
        dab = cKDTree(b).query(a)[0]
        dba = cKDTree(a).query(b)[0]
        d = np.concatenate([dab, dba]) * 1e3
        out[mesh] = {"sha256": hashlib.sha256((assets / f"{mesh}.stl").read_bytes()).hexdigest(),
                     "max_vertex_distance_mm": round(float(d.max()), 4),
                     "p99_vertex_distance_mm": round(float(np.percentile(d, 99)), 4)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
