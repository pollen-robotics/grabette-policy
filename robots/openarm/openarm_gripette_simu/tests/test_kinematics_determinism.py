"""Task 29: Kinematics IK answers do not depend on where placo allocated its tasks.

placo 0.9.16 sums a solver's tasks into the QP in heap-address order; gripette_core.Kinematics
rebuilds its solver until the order is the canonical (name-sorted) one.
"""
import hashlib
import os

import numpy as np
import pytest

from gripette_core import kinematics as gk
from openarm_gripette_simu.kinematics import Kinematics


def test_canonical_task_order_under_heap_perturbation():
    """Kinematics built after different heap perturbations (the condition that gave up to 5
    different answer sets to the same 15 IK queries before the fix) all get the canonical task
    order and bit-identical IK answers."""
    Q = np.random.default_rng(0).uniform(-0.6, 0.6, size=(10, 7))
    keep, digests = [], set()
    for k in range(6):
        keep.append([bytearray(600 + 97 * k + 13 * j) for j in range(k % 7 + 1)])
        kin = Kinematics(position_weight=100.0, orientation_weight=10.0)
        order = gk.solver_task_order(kin.solver)
        assert order == sorted(order) == ["r_camera_orientation", "r_camera_position", "regularization"]
        out = [kin.inverse(kin.forward(q), np.zeros(7), n_iter=20) for q in Q]
        digests.add(hashlib.sha1(np.asarray(out).tobytes()).hexdigest())
        keep.append(kin)
    assert len(digests) == 1


class _FakeSolver:
    """dump_status prints `text` on the C++ stdout (fd 1), as placo does."""

    def __init__(self, text: str, count: int):
        self.text, self.count = text, count

    def dump_status(self):
        os.write(1, self.text.encode())

    def tasks_count(self):
        return self.count


def test_task_order_parse_guard():
    """The order is read from placo's dump_status text; a format it cannot parse into exactly
    tasks_count() distinct names raises (another placo version) instead of being accepted."""
    ok = "* Kinematics Tasks:\n  * b [position]\n    - Priority: soft\n  * a [orientation]\n"
    assert gk.solver_task_order(_FakeSolver(ok, 2)) == ["b", "a"]
    with pytest.raises(RuntimeError, match="cannot read the placo task order"):
        gk.solver_task_order(_FakeSolver(ok, 3))                       # a task the dump did not list
    with pytest.raises(RuntimeError, match="cannot read the placo task order"):
        gk.solver_task_order(_FakeSolver("Tasks: b, a\n", 2))          # another format
    with pytest.raises(RuntimeError, match="cannot read the placo task order"):
        gk.solver_task_order(_FakeSolver("  * a [x]\n  * a [y]\n", 2))  # duplicate names
