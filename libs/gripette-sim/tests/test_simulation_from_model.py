"""Simulation.from_model sets up exactly what the path constructor does."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")      # Simulation creates a Renderer eagerly

import numpy as np  # noqa: E402

from gripette_sim.simulation import Simulation  # noqa: E402

# Minimal gripper: the two gripper joints + actuators and a gripette_cam.
SCENE = """
<mujoco>
  <visual><global offwidth="1296" offheight="972"/></visual>
  <worldbody>
    <body name="root">
      <camera name="gripette_cam" pos="0 0 0.1"/>
      <body name="p"><joint name="proximal" type="hinge" range="-1.57 0"/>
        <geom type="box" size="0.01 0.01 0.01"/>
        <body name="d"><joint name="distal" type="hinge" range="0 1.57"/>
          <geom type="box" size="0.01 0.01 0.01" pos="0 0 0.03"/></body></body>
    </body>
  </worldbody>
  <actuator>
    <position name="proximal" joint="proximal" kp="10"/>
    <position name="distal" joint="distal" kp="10"/>
  </actuator>
</mujoco>
"""


def test_from_model_matches_path_constructor(tmp_path):
    path = tmp_path / "scene.xml"
    path.write_text(SCENE)
    ref = Simulation(path, arm_joint_names=[])
    sim = Simulation.from_model(ref.model, arm_joint_names=[])
    assert set(vars(sim)) == set(vars(ref))
    assert sim.model is ref.model and sim.data is not ref.data
    assert sim.actuator_names == ref.actuator_names == ["proximal", "distal"]
    assert sim._cam_id == ref._cam_id >= 0
    np.testing.assert_array_equal(sim._actuator_gainprm0, ref._actuator_gainprm0)
    sim.reset_joints(np.array([-0.5, 0.5]))
    np.testing.assert_allclose(sim.get_joint_positions(), [-0.5, 0.5])
    assert sim.render_camera(out_size=(96, 72)).shape == (72, 96, 3)
