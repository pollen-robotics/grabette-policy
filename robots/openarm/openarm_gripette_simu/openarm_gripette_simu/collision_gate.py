"""OpenArm collision gate: is a joint configuration collision-free, with a margin?

One gate, `ArmCollisionGate`, for every place that must keep the arm out of collisions: the
per-episode placement search of the sim data generation, the sim eval's per-frame check, and
the servers' `joint_gate` hook (gripette_core.arm_service.ArmServicer; `as_joint_gate`, used by
grpc_server_real and the sim eval's server): an instance
is a plain callable `(q (7 arm joints, ArmSpec order, rad), held) -> reason str | None`, so MuJoCo stays
in this package and out of gripette-core.

WHAT IS CHECKED (MuJoCo collision detection, mj_collision, on the robot's own collision geoms:
the convex hulls MuJoCo builds of the URDF meshes. Hulls never read farther than the meshes, so
the gate errs on the safe side. Checked against the exact meshes (coal BVH distance; Task 25,
grabette-simgen scripts/collision_gate/hull_vs_mesh.py, wrist_pair.py): the only pair whose
coarse hulls refuse real configurations is the wrist yoke / Gripette, excluded below with its
evidence; so no CoACD decomposition. `mesh_distance` gives the exact distance when a hull
contact must be confirmed.)
    * arm vs arm: every pair of robot links that are not joined by one joint (MuJoCo's own
      parent filter), the Gripette and its fingers included, minus EXCLUDED_PAIRS;
    * arm vs body: the moving links vs the robot's fixed base (the pedestal column and the
      shoulder motor at its top): the same mechanism, the base is just another link;
    * arm vs table: TABLE_GUARDED links (all moving links except the Gripette subtree) vs the
      table plane z = table_z (base frame), when a table height is given. The Gripette is not
      guarded against the table: its fingertips touch the table at a grasp, as in the human
      demonstration, and its table clearance is the data's own (the generation rejects
      table penetration of the gripper mesh).
    Not checked: the gripper vs the objects it handles (contact during the grasp is expected),
    and nothing outside the robot except the table plane.

MARGIN: a configuration is refused when any checked pair is closer than GATE_MARGIN (m), 10 mm.
Why (Task 25 report): on the 104 arm-reachable episodes of the pilot_v15_eye100 seeds the closest
checked pair over every frame is >= 17.0 mm (the shoulder pitch link / upper arm, a fixed
clearance at the roll limit; arm vs base and vs table >= 20 mm), so 10 mm refuses no episode the
demonstrations need, while covering what the check does not see: the arm's tracking error
(a few mm), the joints between the 30 fps checks, and mounting / model tolerance. 20 mm (the
pedestal / table margins of retarget.Limits) would refuse every episode on that fixed 17 mm
clearance.

FAST: one call = mj_kinematics + mj_collision on a model holding only the robot's collision
geoms and the plane (visual geoms and the geoms inside another hull of their link removed); the
broad phase prunes far pairs, the narrow phase runs only within the detection distance:
~0.3-0.6 ms per call (see the Task 25 report).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from openarm_gripette_model import names

from .kinematics import ARM_JOINT_NAMES

SIDE = "r"
ROBOT_ROOT_BODY = names.BASE_LINK                  # the fixed base: pedestal column + shoulder motor
GRIPETTE_ROOT_BODY = names.link(SIDE, "link7")     # wrist pitch link = the Gripette (camera, fingers)
FINGER_JOINTS = names.gripper_joints(SIDE)

# Refuse a configuration closer than this to a collision (m): see the module doc.
GATE_MARGIN = 0.010
# The gate on the commands SENT to the motors (ArmServicer's setpoint_gate) sits this far (m) inside
# the gate on the targets: a target may be held AT the margin, and the interpolated command wobbles
# around it by less than this.
SETPOINT_SLACK = 0.002

# Link pairs never checked although MuJoCo would (no joint-adjacency between them in its filter):
EXCLUDED_PAIRS = (
    # the shoulder pitch link sits on the column top: always overlapping (-3.3 mm) in every
    # configuration, it is the joint's own bearing (MuJoCo's parent filter skips parent-child
    # pairs, except when the parent is welded to the world, as this base is)
    (ROBOT_ROOT_BODY, names.link(SIDE, "link1")),
    # the Gripette's own finger mechanism (distal finger vs the gripper body it closes against)
    (GRIPETTE_ROOT_BODY, names.link(SIDE, "distal_part")),
    # the wrist: the wrist yaw link's yoke (link5) vs the Gripette, two joints apart (wrist roll,
    # wrist pitch: their relative pose depends on those two joints only). Exhaustively over the
    # driver limits (|roll| <= 40, |pitch| <= 80 deg, 2 deg grid; Task 25 scripts/collision_gate/
    # wrist_pair.py) the exact meshes never come closer than 4.25 mm (a built-in clearance), while
    # their convex hulls (the yoke's is coarse: hull / mesh volume 7-12) overlap by up to 6 mm and
    # are within 10 mm in 77 % of the range: checked, this pair would refuse ordinary wrist poses
    # for a collision that cannot happen. Since the 2026-12-03 export link5 also carries the former
    # wrist-roll side branch J7_E (its own body before, checked against the Gripette): re-measured
    # with that part in (S1, wrist_pair.py "J7_E"), see the S1 report.
    (names.link(SIDE, "link5"), GRIPETTE_ROOT_BODY),
)

_BIT_ROBOT, _BIT_TABLE = 1, 2
TABLE_PLANE = "collision_gate_table"


def _default_scene() -> Path:
    from .retarget import DEFAULT_SCENE
    return DEFAULT_SCENE


@dataclass(frozen=True)
class Gap:
    """The closest checked pair of a configuration: dist (m, negative = penetration; capped at
    the detection distance when nothing is closer), kind "self" | "body" | "table" | None
    (nothing within the detection distance), pair (link names; the table is TABLE_PLANE)."""
    dist: float
    kind: str | None
    pair: tuple[str, str] | None


class ArmCollisionGate:
    """Collision gate of the OpenArm + Gripette (module doc).

    margin: refuse closer than this (m). detect: contact detection distance (m, >= margin;
    default = margin): gaps beyond it read as `detect` (a measurement can ask for more).
    table_z: table top height in the robot base frame (m), None = no table check; settable
    (`table_z` property). scene: a scene holding the robot (default: retarget's table_grasp.xml;
    its table, objects, floor and pedestal proxy are not used). prune: drop the collision geoms
    lying inside another hull of their link (`_contained_geoms`; same results, faster).
    exclude: link pairs not checked (default EXCLUDED_PAIRS; `()` checks them too, for the
    measurements that justify the exclusions).
    """

    def __init__(self, margin: float = GATE_MARGIN, detect: float | None = None,
                 table_z: float | None = None, scene: str | Path | None = None, prune: bool = True,
                 exclude=EXCLUDED_PAIRS):
        from gripette_sim.simulation import inline_scene_xml
        self.margin = float(margin)
        self.detect = self.margin if detect is None else float(detect)
        if self.detect < self.margin:
            raise ValueError(f"detect {self.detect} < margin {self.margin}")
        spec = mujoco.MjSpec.from_string(inline_scene_xml(Path(scene or _default_scene())))
        robot = _subtree_names(spec, ROBOT_ROOT_BODY)
        gripette = _subtree_names(spec, GRIPETTE_ROOT_BODY)
        for b in [b for b in spec.worldbody.bodies if b.name != ROBOT_ROOT_BODY]:
            spec.delete(b)                                   # table, objects
        for g in list(spec.worldbody.geoms):
            spec.delete(g)                                   # floor, pedestal proxy
        for g in [g for g in spec.geoms if not (g.contype or g.conaffinity)]:
            spec.delete(g)                                   # visual geoms
        for i, g in enumerate(spec.geoms):
            g.name = g.name or f"_gate_geom{i}"
        inner = _contained_geoms(spec.compile()) if prune else set()
        for g in [g for g in spec.geoms if g.name in inner]:
            spec.delete(g)                                   # inside another hull of its link: no effect
        self.n_pruned = len(inner)
        for g in spec.geoms:
            g.contype = _BIT_ROBOT
            g.conaffinity = _BIT_ROBOT | (_BIT_TABLE if g.parent.name not in gripette
                                          and g.parent.name != ROBOT_ROOT_BODY else 0)
            g.margin, g.gap = self.detect, 0.0
        self.exclude = tuple(tuple(p) for p in exclude)
        for a, b in self.exclude:
            ex = spec.add_exclude()
            ex.bodyname1, ex.bodyname2 = a, b
        # the table plane on a mocap body (world geoms are posed once, at compile time), compiled
        # with its bit set (MuJoCo also filters by the per-body OR of the geom bits, fixed at
        # compile time); the `table_z` setter moves the body and switches the geom
        table = spec.worldbody.add_body(name=TABLE_PLANE, mocap=True)
        table.add_geom(name=TABLE_PLANE, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1],
                       contype=_BIT_TABLE, conaffinity=0, margin=self.detect, gap=0.0)
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self._mocap = m.body_mocapid[m.body(TABLE_PLANE).id]
        self._qadr = [m.jnt_qposadr[m.joint(n).id] for n in ARM_JOINT_NAMES]
        self._fadr = [m.jnt_qposadr[m.joint(n).id] for n in FINGER_JOINTS]
        self._plane = m.geom(TABLE_PLANE).id
        self._root = m.body(ROBOT_ROOT_BODY).id
        self._names = [m.body(b).name for b in range(m.nbody)]
        assert set(self._names[1:]) == robot | {TABLE_PLANE}, "the gate model must hold the robot alone"
        self.table_z = table_z

    @property
    def table_z(self) -> float | None:
        return self._table_z

    @table_z.setter
    def table_z(self, z: float | None) -> None:
        self._table_z = None if z is None else float(z)
        on = self._table_z is not None
        self.model.geom_contype[self._plane] = _BIT_TABLE if on else 0
        self.data.mocap_pos[self._mocap] = [0.0, 0.0, self._table_z if on else 0.0]

    def _collide(self, q, fingers) -> None:
        m, d = self.model, self.data
        q = np.asarray(q, dtype=float)
        d.qpos[self._qadr] = q
        d.qpos[self._fadr] = fingers
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)

    def gap(self, q, fingers=(0.0, 0.0)) -> Gap:
        """The closest checked pair at arm joints q (7, ARM_JOINT_NAMES order, rad) and finger
        joints `fingers` (proximal, distal; rad, real convention, 0 = open)."""
        self._collide(q, fingers)
        d, best = self.data, Gap(self.detect, None, None)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist < best.dist:
                best = self._describe(c)
        return best

    def gaps(self, q, fingers=(0.0, 0.0)) -> dict[str, Gap]:
        """The closest pair of each kind within the detection distance ({kind: Gap})."""
        self._collide(q, fingers)
        out: dict[str, Gap] = {}
        for i in range(self.data.ncon):
            if self.data.contact[i].dist >= self.detect:   # mesh pairs report extra points beyond it
                continue
            g = self._describe(self.data.contact[i])
            if g.kind not in out or g.dist < out[g.kind].dist:
                out[g.kind] = g
        return out

    def _describe(self, c) -> Gap:
        g1, g2 = int(c.geom[0]), int(c.geom[1])
        if self._plane in (g1, g2):
            other = g2 if g1 == self._plane else g1
            return Gap(float(c.dist), "table", (self._names[self.model.geom_bodyid[other]], TABLE_PLANE))
        b1, b2 = sorted((int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])))
        kind = "body" if self._root in (b1, b2) else "self"
        return Gap(float(c.dist), kind, (self._names[b1], self._names[b2]))

    def mesh_distance(self, pair: tuple[str, str]) -> float:
        """Exact distance (m, 0 = touching or interpenetrating) between the original triangle
        meshes of two robot links at the configuration of the last gap/gaps call: coal's BVH
        distance (coal ships with placo), not the convex hulls. For confirming a hull contact
        (the hulls are conservative: never farther than the meshes)."""
        import coal
        m, d = self.model, self.data
        b1, b2 = (m.body(n).id for n in pair)
        req, res, best = coal.DistanceRequest(), coal.DistanceResult(), np.inf
        for g1 in self._mesh_geoms(b1):
            for g2 in self._mesh_geoms(b2):
                res.clear()
                best = min(best, coal.distance(self._bvh(g1), self._pose(g1), self._bvh(g2), self._pose(g2), req, res))
        return float(max(best, 0.0))

    def _mesh_geoms(self, b: int) -> list[int]:
        m = self.model
        return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]

    def _bvh(self, g: int):
        import coal
        cache = self.__dict__.setdefault("_bvhs", {})
        if g not in cache:
            m = self.model
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]].astype(int)
            b = coal.BVHModelOBBRSS()
            b.beginModel(len(f), len(v))
            b.addVertices(v)
            b.addTriangles(f)
            b.endModel()
            cache[g] = b
        return cache[g]

    def _pose(self, g: int):
        import coal
        return coal.Transform3s(self.data.geom_xmat[g].reshape(3, 3).copy(), self.data.geom_xpos[g].copy())

    def check(self, q, fingers=(0.0, 0.0)) -> str | None:
        """None if q is at least `margin` from every checked collision, else the reason."""
        g = self.gap(q, fingers)
        if g.dist >= self.margin:
            return None
        return self._reason(g)

    def _reason(self, g: Gap) -> str:
        return f"{g.kind} collision {g.dist * 1000:.1f} mm < {self.margin * 1000:.0f} mm: {g.pair[0]} / {g.pair[1]}"

    def __call__(self, q, held=None) -> str | None:
        """`joint_gate` form (gripette_core ArmServicer): arm joints -> reason or None (fingers
        taken open). held (the last accepted target) is not used: no exception for a retreat."""
        return self.check(q)

    def as_joint_gate(self):
        """A `joint_gate` for gripette_core's ArmServicer: (arm joints, held) -> reason or None
        (fingers taken open: the arm server does not know the Gripette's finger state).

        held: the last accepted target (the servicer passes it). A solution inside the margin
        still passes when its closest gap is larger than the held one's (a retreat), as rebot's
        GeomClearance.as_joint_gate: an arm that ended up inside the margin must be able to leave
        it, not be deadlocked by a gate that refuses every escape. Compared with the target, not
        the measured pose: an arm sitting closer to the obstacle than its target (sag, overshoot)
        would make every step into the obstacle look like a retreat."""
        def gate(q, held=None):
            g = self.gap(q)
            if g.dist >= self.margin:
                return None
            if held is not None and g.dist > self.gap(held).dist:
                return None                                 # retreating: always allowed
            return self._reason(g)

        return gate


def _contained_geoms(m: mujoco.MjModel, tol: float = 1e-6) -> set[str]:
    """Names of the mesh geoms whose convex hull lies inside the convex hull of another mesh geom
    of the same body (screws, inserts): MuJoCo collides a mesh as its hull, so the distance to
    such a geom is never smaller than to its container and dropping it changes no result; it
    only saves narrow-phase calls."""
    from scipy.spatial import ConvexHull
    hulls = {}                                       # geom -> (hull vertices, facet equations), body frame
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        v = v @ R.reshape(3, 3).T + m.geom_pos[g]
        h = ConvexHull(v)
        hulls[g] = (v[h.vertices], h.equations)
    out: set[str] = set()
    for g, (vg, _) in hulls.items():
        for h, (_, eq) in hulls.items():
            if h == g or m.geom_bodyid[h] != m.geom_bodyid[g] or m.geom(h).name in out:
                continue
            if np.all(vg @ eq[:, :3].T + eq[:, 3] <= tol):
                out.add(m.geom(g).name)
                break
    return out


def _subtree_names(spec: mujoco.MjSpec, root: str) -> set[str]:
    out, todo = set(), [spec.body(root)]
    while todo:
        b = todo.pop()
        out.add(b.name)
        todo.extend(b.bodies)
    return out
