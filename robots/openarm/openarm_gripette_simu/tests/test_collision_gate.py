"""The OpenArm collision gate (collision_gate.ArmCollisionGate, Task 25).

    uv run pytest robots/openarm/openarm_gripette_simu/tests/test_collision_gate.py
"""
import numpy as np
import pytest

from openarm_gripette_simu.collision_gate import (
    EXCLUDED_PAIRS,
    GATE_MARGIN,
    GRIPETTE_ROOT_BODY,
    TABLE_PLANE,
    ArmCollisionGate,
)
from openarm_gripette_model import names
from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES

WRIST_YOKE = names.link("r", "link5")      # wrist yaw link: its yoke (+ J7_E since N2)


@pytest.fixture(scope="module")
def gate():
    return ArmCollisionGate(detect=0.02)


@pytest.fixture(scope="module")
def configs(gate):
    """Random arm configurations in the URDF ranges (fixed generator)."""
    m = gate.model
    rng = np.random.default_rng(0)
    lo = np.array([m.jnt_range[m.joint(n).id][0] for n in ARM_JOINT_NAMES])
    hi = np.array([m.jnt_range[m.joint(n).id][1] for n in ARM_JOINT_NAMES])
    return rng.uniform(lo, hi, size=(200, 7))


def test_zero_pose_clear(gate):
    """The arm hanging straight (all joints 0) collides with nothing."""
    assert gate.check(np.zeros(7)) is None
    assert gate(np.zeros(7)) is None                        # joint_gate form


def test_self_and_base_collisions_detected(gate, configs):
    """Random configurations: some interpenetrate the arm itself or its base, and the gate refuses
    them with a reason naming the pair; excluded pairs are never reported."""
    kinds = {}
    for q in configs:
        for g in gate.gaps(q).values():
            assert tuple(g.pair) not in EXCLUDED_PAIRS and tuple(reversed(g.pair)) not in EXCLUDED_PAIRS
            if g.dist < 0 and g.kind != "table":
                kinds[g.kind] = q
    assert {"self", "body"} <= set(kinds)
    for kind, q in kinds.items():
        r = gate.check(q)
        assert r is not None and r.startswith(("self", "body")) and gate(q) == r


def test_table(gate):
    """The table plane: off by default; a table above an arm link's origin cuts it."""
    q = np.zeros(7)
    assert gate.table_z is None
    m, d = gate.model, gate.data
    gate.gap(q)
    elbow = d.xpos[m.body(names.link("r", "link4")).id][2]          # forearm link origin
    try:
        gate.table_z = elbow + 0.01
        gs = gate.gaps(q)
        assert "table" in gs and gs["table"].dist < 0 and gs["table"].pair[1] == TABLE_PLANE
        assert gate.check(q).startswith(("table", "self", "body"))
        gate.table_z = -1.0                                 # far below
        assert "table" not in gate.gaps(q)
    finally:
        gate.table_z = None
    assert "table" not in gate.gaps(q)


def test_gripette_not_checked_against_table():
    """The arm hanging straight down (q = 0): a table through the Gripette (between its finger
    origins and the wrist link above it) is not a violation (the gripper's table clearance is the
    data's own), while the same table 6 cm higher cuts the wrist link and is."""
    g = ArmCollisionGate(detect=0.02)
    q = np.zeros(7)
    m, d = g.model, g.data
    g.gap(q)
    grip = {b for b in range(m.nbody) if _in_subtree(m, b, m.body(GRIPETTE_ROOT_BODY).id)}
    z_grip_top = max(d.xpos[b][2] for b in grip if b != m.body(GRIPETTE_ROOT_BODY).id)
    g.table_z = z_grip_top                                  # finger origins: through the Gripette
    assert "table" not in g.gaps(q) and g.check(q) is None or not g.check(q).startswith("table")
    g.table_z = z_grip_top + 0.15                           # through the wrist links too
    gs = g.gaps(q)
    assert "table" in gs and gs["table"].pair[0] not in {m.body(b).name for b in grip}


def _in_subtree(m, b, root) -> bool:
    while b > 0 and b != root:
        b = int(m.body_parentid[b])
    return b == root


def test_pruning_changes_nothing(configs):
    """Dropping the geoms inside another hull of their link gives the same gaps."""
    a = ArmCollisionGate(detect=0.02, table_z=0.35)
    b = ArmCollisionGate(detect=0.02, table_z=0.35, prune=False)
    assert a.n_pruned > 0 and a.model.ngeom < b.model.ngeom
    for q in configs[:60]:
        ga, gb = a.gap(q), b.gap(q)
        assert ga.dist == pytest.approx(gb.dist, abs=1e-9) and ga.kind == gb.kind


def test_mesh_distance(gate, configs):
    """The exact mesh distance confirms a deep hull interpenetration (0) and is never below the
    hull distance (the hulls are conservative)."""
    deep = near = 0
    for q in configs:
        for g in gate.gaps(q).values():
            if g.kind == "table":
                continue
            e = gate.mesh_distance(g.pair)
            assert e >= g.dist - 1e-4, (g, e)
            if g.dist < -0.02:
                deep += e == 0.0
            elif g.dist > 0:
                near += 1
    assert deep and near


def test_wrist_pair_excluded(gate):
    """The wrist yoke / Gripette pair (built-in clearance, coarse hull) is not checked."""
    assert (WRIST_YOKE, GRIPETTE_ROOT_BODY) in EXCLUDED_PAIRS
    q = np.zeros(7)
    q[ARM_JOINT_NAMES.index(names.arm_joints("r")[6])] = np.radians(-60)
    for g in gate.gaps(q).values():
        assert set(g.pair) != {WRIST_YOKE, GRIPETTE_ROOT_BODY}


def test_exclude_argument(gate):
    """exclude=() checks the excluded pairs too (for the evidence scripts); the default is
    EXCLUDED_PAIRS: at q = 0 the wrist yoke / Gripette hulls are the closest self pair only
    without the exclusions."""
    assert gate.exclude == EXCLUDED_PAIRS
    every = ArmCollisionGate(detect=0.02, exclude=())
    assert every.exclude == () and every.model.nexclude == 0 and gate.model.nexclude == len(EXCLUDED_PAIRS)
    wrist = {WRIST_YOKE, GRIPETTE_ROOT_BODY}
    q = np.zeros(7)
    assert set(every.gaps(q)["self"].pair) == wrist
    assert all(set(g.pair) != wrist for g in gate.gaps(q).values())


# Arm joints (deg, ARM_JOINT_NAMES order) along a path of the Gripette into the pedestal column: from
# HOME (0, 0, 0, 90, 0, 0, 0), P moved to x ~ 0 then toward the column in 5 mm steps, through the
# server's driver-limited IK (test_arm_gate_servicer.py; /home/steve/Data/rig_calib/armgate/
# servicer_probe.py). Closest checked pair: base_link / r_link7, gap 10 (clear), 6.4, 1.6, -8.2 mm.
COLUMN_PATH_DEG = {
    "clear": [-71.44, -6.0, -11.29, 111.81, -9.94, -8.13, 49.04],
    "near": [-71.22, -6.0, -12.69, 111.45, -10.43, -9.47, 48.95],
    "inside": [-70.96, -6.0, -14.08, 111.05, -10.91, -10.81, 48.84],
    "hit": [-70.35, -6.0, -16.85, 110.17, -11.81, -13.53, 48.59],
}
COLUMN_PATH = {k: np.radians(v) for k, v in COLUMN_PATH_DEG.items()}


def test_joint_gate_refuses_gripette_into_pedestal(gate):
    """as_joint_gate (the ArmServicer hook): the Gripette into the pedestal column is refused with
    the pair named; a clear configuration passes."""
    jg = gate.as_joint_gate()
    assert jg(COLUMN_PATH["clear"]) is None and jg(np.zeros(7)) is None
    for k in ("near", "inside", "hit"):
        r = jg(COLUMN_PATH[k])
        assert r is not None and r.startswith("body collision"), (k, r)
        assert names.BASE_LINK in r and GRIPETTE_ROOT_BODY in r


def test_joint_gate_allows_a_retreat():
    """Held (the last accepted target) inside the margin: a solution closer still is refused, one
    farther away passes even if still inside the margin: the arm can always leave (rebot pattern)."""
    jg = ArmCollisionGate().as_joint_gate()
    held = COLUMN_PATH["inside"]
    assert jg(COLUMN_PATH["hit"], held) is not None
    assert jg(held, held) is not None                       # not a retreat
    assert jg(COLUMN_PATH["near"], held) is None            # 6.4 mm > 1.6 mm: retreating
    assert jg(COLUMN_PATH["clear"], held) is None
    assert jg(COLUMN_PATH["near"], COLUMN_PATH["clear"]) is not None
    assert jg(COLUMN_PATH["near"]) is not None              # nothing held: refused


def test_margin_default():
    g = ArmCollisionGate()
    assert g.margin == GATE_MARGIN == g.detect
    with pytest.raises(ValueError):
        ArmCollisionGate(margin=0.02, detect=0.01)
