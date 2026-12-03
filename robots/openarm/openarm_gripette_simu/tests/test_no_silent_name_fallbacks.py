"""No silent fallback when a name is missing (issue #42 review M3, M4, M6, M9).

After a rename or a re-export, a stale name must fail loudly, never quietly
drop a guarded body, index the wrong joint, skip a tip check, use another
model's finger names or lose a gain.
"""

import threading
from pathlib import Path

import mujoco
import numpy as np
import pytest
from openarm_gripette_model import OPENARM_RIGHT_XML, names

SCENES = Path(__file__).resolve().parents[1] / "scenes"


@pytest.fixture(scope="module")
def eval_model():
    from openarm_gripette_simu.simulation import _load_model
    return _load_model((SCENES / "table_grasp.xml").resolve())


# M3: pedestal clearance ------------------------------------------------------

@pytest.mark.parametrize("attr, value", [
    ("PEDESTAL_ACTIVE_BODIES", (names.link("r", "link3"), "no_such_body")),
    ("WRIST_ROLL_MIMIC", "no_such_joint"),
    ("ARM_JOINT_NAMES", ["no_such_joint", *names.arm_joints("r")[1:]]),
])
def test_pedestal_refuses_a_missing_name(eval_model, monkeypatch, attr, value):
    from openarm_gripette_simu import pedestal
    monkeypatch.setattr(pedestal, attr, value)
    with pytest.raises(ValueError, match="no_such"):
        pedestal.PedestalClearance(eval_model)


def test_pedestal_guards_every_listed_body(eval_model):
    from openarm_gripette_simu.pedestal import PEDESTAL_ACTIVE_BODIES, PedestalClearance
    pc = PedestalClearance(eval_model)
    guarded = {eval_model.body(eval_model.geom_bodyid[g]).name for g in pc.arm_geom_ids}
    assert guarded == set(PEDESTAL_ACTIVE_BODIES)


# M9: start-pose tip check (free-floating Grabette scene) ---------------------

def test_start_collision_refuses_a_missing_tip_site():
    from openarm_gripette_simu.start_collision import StartCollisionChecker
    with pytest.raises(ValueError, match="no_such_site"):
        StartCollisionChecker(SCENES / "grabette_grasp.xml", tip_sites=("no_such_site",))


def test_start_collision_default_tips_exist_in_the_grabette_scene():
    from openarm_gripette_simu.start_collision import StartCollisionChecker
    c = StartCollisionChecker(SCENES / "grabette_grasp.xml")
    assert len(c._tip_ids) == 2


def test_start_collision_tip_check_can_be_disabled_explicitly():
    from openarm_gripette_simu.start_collision import StartCollisionChecker
    c = StartCollisionChecker(SCENES / "grabette_grasp.xml", tip_sites=())
    assert c._tip_ids == []


# M4: gripper gRPC servicer ---------------------------------------------------

def test_gripper_servicer_requires_the_sims_finger_names():
    from gripette_sim.gripper_service import GripperServicer

    class SimWithoutNames:  # a double that forgot gripper_joint_names
        pass

    with pytest.raises(AttributeError, match="gripper_joint_names"):
        GripperServicer(SimWithoutNames(), None, threading.Lock(), 0.0)


def test_gripper_servicer_uses_the_sims_finger_names():
    from gripette_sim.gripper_service import GripperServicer

    class Sim:
        gripper_joint_names = list(names.gripper_joints("r"))

    s = GripperServicer(Sim(), None, threading.Lock(), 0.0)
    assert s._gripper_joints == list(names.gripper_joints("r"))


# M6: finger gains survive a re-export -----------------------------------------

def test_compiled_actuator_gains():
    """Finger kp 120 (compliant over-close), arm kp 500. The Onshape export
    config keys its finger gains by JOINT NAME (config.json.mujoco): if the
    names and the keys drift apart, the fingers silently get the arm's 500."""
    m = mujoco.MjModel.from_xml_path(str(OPENARM_RIGHT_XML))
    for name in names.gripper_joints("r"):
        a = m.actuator(name)
        assert a.gainprm[0] == 120.0 and a.biasprm[1] == -120.0, name
    for name in names.arm_joints("r"):
        a = m.actuator(name)
        assert a.gainprm[0] == 500.0 and a.biasprm[1] == -500.0, name
    assert np.all(m.dof_armature[[m.joint(n).dofadr[0] for n in names.arm_joints("r")]] == 0.1)
