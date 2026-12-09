"""grab_coke_can housing fit (tasks/grab_coke_can/ground_pick.py): the grounded can touches
the housing and the distal at the recorded finger offset, and does not fit at the real angles."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from grabette_simgen.grounding import Grounding

TASK = Path(__file__).resolve().parents[1] / "grabette_simgen" / "tasks" / "grab_coke_can"


@pytest.fixture(scope="module")
def gp():
    spec = importlib.util.spec_from_file_location("ground_pick", TASK / "ground_pick.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def episode():
    gr = Grounding.from_json(TASK / "grounding.json")
    return gr.episodes[0], str(gr.rig.scene_xml)


def test_grounded_can_sits_against_housing_and_distal(gp, episode):
    e, scene = episode
    assert e["object_pose_source"] == "housing_fit"
    m, d, can, parts = gp._fit_model(scene, 0.033, 0.115)
    gp._pose_gripper(m, d, gp._contact_pose(e, 0.115 / 2),
                     np.asarray(e["grip_traj_real"][-1][1:]) + e["grip_fit_offset_real"])
    w = gp._score(m, d, can, parts, e["object_pose_L"][:2], 0.115 / 2)
    assert w <= gp.MAX_PEN + 1e-6        # finite: touches housing and distal


def test_can_does_not_fit_at_the_real_angles(gp, episode):
    e, scene = episode
    r = gp.fit_xy(gp._contact_pose(e, 0.115 / 2), e["grip_traj_real"][-1][1:], 0.033, 0.115,
                  e["object_pose_L"][:2], scene)
    assert r is None or r[2] > gp.MAX_PEN
