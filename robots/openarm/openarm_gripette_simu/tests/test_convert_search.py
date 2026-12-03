"""Nominal placement search of examples/convert_to_jointspace.py: default grids unchanged,
configurable grids, scores exposed.

    uv run pytest robots/openarm/openarm_gripette_simu/tests/test_convert_search.py
"""
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "examples" / "convert_to_jointspace.py"


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("convert_to_jointspace", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakePool:
    """pool.map stand-in: scores a placement by a smooth bump around `peak` (x, y, psi)."""

    def __init__(self, peak):
        self.peak, self.grids = np.asarray(peak), []

    def map(self, fn, grid, chunksize=1):
        self.grids.append(list(grid))
        out = []
        for p in grid:
            d = (np.array([p.x, p.y, p.psi_deg]) - self.peak) / [0.1, 0.1, 30.0]
            out.append((p, int(1000 * np.exp(-d @ d)), 0.0))
        return out


def test_default_grids_unchanged(cli):
    """The defaults are the original hard-coded grids (704 coarse, 729 fine placements)."""
    pool = _FakePool((0.2, -0.1, 15.0))
    best, ok = cli.search_nominal(pool, 0.35, 1)
    coarse = {(round(p.x, 6), round(p.y, 6), round(p.psi_deg, 6)) for p in pool.grids[0]}
    old = {(round(x, 6), round(y, 6), round(p, 6)) for x, y, p in itertools.product(
        np.arange(0.05, 0.401, 0.05), np.arange(-0.40, 0.101, 0.05), np.arange(-45.0, 60.1, 15.0))}
    assert coarse == old and len(pool.grids[0]) == 704
    assert len(pool.grids[1]) == 729 + 1
    assert (best.x, best.y, best.psi_deg) == pytest.approx((0.2, -0.1, 15.0))
    assert best.table_z == 0.35


def test_init_worker_kinematics_kwargs(cli):
    """kin_kw reaches the worker's Kinematics (driver-aware limits); default stays Kinematics()."""
    from openarm_gripette_simu.kinematics import driver_ik_limits
    drv = [(-75, 75), (-9, 90), (-85, 85), (0, 135), (-85, 85), (-40, 40), (-80, 80)]
    lims = driver_ik_limits(drv)
    cli._init_worker({}, 10, None, {"joint_limits": lims, "orientation_weight": 10.0})
    np.testing.assert_allclose(cli._W["rt"].q_lo, [v for _, v, _ in lims])
    np.testing.assert_allclose(cli._W["rt"].q_hi, [v for _, _, v in lims])
    cli._init_worker({}, 10, None)
    assert cli._W["rt"].q_lo[1] < np.radians(-9.0)                   # URDF r_arm_roll, below the driver's


def test_custom_grid_and_scores(cli):
    """A peak outside the default box is found with a wider coarse box; scores lists all."""
    pool = _FakePool((-0.10, -0.50, -60.0))
    scores = []
    best, ok = cli.search_nominal(pool, 0.3, 1, coarse_axes=((-0.2, 0.2, 0.05), (-0.6, 0.0, 0.05), (-75, 30, 15)),
                                  fine_steps=((0.02, 0.01), (6.0, 3.0)), scores=scores)
    assert (best.x, best.y, best.psi_deg) == pytest.approx((-0.10, -0.50, -60.0))
    assert len(pool.grids[0]) == 9 * 13 * 8 and len(pool.grids[1]) == 5 * 5 * 5 + 1
    assert len(scores) == len(pool.grids[0]) + len(pool.grids[1])
    assert max(s[1] for s in scores) == ok
