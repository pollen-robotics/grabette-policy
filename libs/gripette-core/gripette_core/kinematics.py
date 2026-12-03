"""Placo-based kinematics for a Gripette-equipped arm.

Arm-agnostic: everything specific to a robot (URDF, joint names, the extra
DOFs the IK must not drive, the frame names) is supplied as an `ArmSpec`. The
frames are the same PHYSICAL Gripette frames on every arm, so both arms present
the same control frame to the policy; only their spelling is per model (the
OpenArm prefixes them by side, issue #42). The module constants below are the
unprefixed spelling, and the `ArmSpec` defaults.

Forward and inverse kinematics only. No physics, no simulation, no MuJoCo:
the real-hardware drivers import this on machines where the simulation stack
is neither wanted nor installable.
"""

from dataclasses import dataclass, field

import numpy as np
import placo

# Default (unprefixed) Gripette frame names, as the reBot model spells them.
# A model that spells them differently sets them in its ArmSpec.
CAMERA_FRAME = "camera"
GRIPPER_FRAME = "gripper_center"
OAKL_FRAME = "oak_l"   # SLAM / control frame the grasp trajectory commands

# THE control frame: the single frame the whole pipeline (recorded data action,
# IK feasibility filter, arm Cartesian-delta control, server reset, replay) must
# agree on. The policy commands this frame; IK targets it. Change it HERE only.
# Must be oak_l for the current free-floating dataset (the scene is rooted at
# oak_l, so the recorded mocap pose IS the oak_l pose — see collect_grasp_dataset
# and the assert there). Switching to CAMERA_FRAME additionally requires the data
# recording + IK targets to apply the oak_l->camera transform.
CONTROL_FRAME = OAKL_FRAME

# Note on the arm-eval "singularity explosion": solver-level mitigations (extra dq
# damping, a posture task, velocity limits) were investigated and did NOT cleanly
# help — the explosion is an IK branch-flip when the integrator target marches past
# the reachable workspace, which solver-cost tuning can't fix at acceptable
# accuracy. It's handled target-side by the eval gate's singularity guard
# (arm_servicer), not in the solver.


@dataclass(frozen=True)
class ArmSpec:
    """Everything `Kinematics` needs to know about a particular arm.

    Attributes:
        model_dir: directory holding the URDF, used when the caller does not
            pass one explicitly.
        joint_names: the actuated arm joints, in MuJoCo ordering. This is the
            vector `forward()` takes and `inverse()` returns, so its ORDER is
            part of the wire contract with the servicers.
        masked_dofs: DOFs present in the URDF that the IK must not drive —
            gripper fingers. Masking is what keeps the solver from "solving"
            a reach by closing the fingers. Do NOT mask a mimic joint that
            carries the end-effector chain: list it in `mimic_joints`.
        mimic_joints: (mimic, source, ratio) triples, mimic = ratio * source
            (URDF <mimic>, which placo does not apply by itself). FK sets the
            mimic from the source; IK moves both as one DoF via a hard gear
            task. Without this, a mimic that carries the end effector makes
            FK blind to the source joint and IK never uses it (OpenArm wrist
            roll, SIM-1).
        joint_limits: (joint, lo, hi) IK limit overrides in rad, tighter than
            the URDF, e.g. when the real driver clips a joint harder.
        camera_frame, gripper_frame, control_frame: the model's spelling of
            the Gripette camera, palm (gripper_center) and SLAM/control
            (oak_l) frames. Default to the unprefixed module constants.
        control_base_frame, control_offset: optional. When set, the control
            frame is VIRTUAL: `control_frame` is a name that is NOT in the
            URDF, resolved as the model frame `control_base_frame` composed
            with the fixed 4x4 `control_offset` (metres, T_base_P: a
            calibration that is not in the CAD, e.g. the OpenArm's data pose
            frame P on its depth camera). forward()/inverse() on
            `control_frame` then mean P, while forward() on
            `control_base_frame` stays RAW (two names, two poses: the offset
            can never be applied twice). Both None (the reBot): the control
            frame is a model frame, no offset. The offset is stored as a
            tuple of tuples, so the spec stays hashable.
    """
    model_dir: str
    joint_names: tuple[str, ...]
    masked_dofs: tuple[str, ...] = field(default=())
    mimic_joints: tuple[tuple[str, str, float], ...] = field(default=())
    joint_limits: tuple[tuple[str, float, float], ...] = field(default=())
    camera_frame: str = CAMERA_FRAME
    gripper_frame: str = GRIPPER_FRAME
    control_frame: str = CONTROL_FRAME
    control_base_frame: str | None = None
    control_offset: tuple[tuple[float, ...], ...] | None = None

    def __post_init__(self):
        if (self.control_base_frame is None) != (self.control_offset is None):
            raise ValueError("ArmSpec: control_base_frame and control_offset go together")
        if self.control_offset is not None:
            off = tuple(tuple(float(v) for v in row) for row in self.control_offset)
            if len(off) != 4 or any(len(r) != 4 for r in off):
                raise ValueError("ArmSpec.control_offset must be 4x4")
            object.__setattr__(self, "control_offset", off)   # frozen: coerce once
            if self.control_frame == self.control_base_frame:
                raise ValueError("ArmSpec: the virtual control frame needs its own name")


class Kinematics:
    """Placo wrapper for FK/IK on a Gripette-equipped arm."""

    def __init__(self, spec: ArmSpec, model_dir=None,
                 position_weight: float = 100.0,
                 orientation_weight: float = 1.0):
        """
        Args:
            spec: the arm's URDF, joint names and masked DOFs.
            model_dir: URDF dir (defaults to `spec.model_dir`).
            position_weight, orientation_weight: Placo frame-task weights
                (default 100:1). The eval server uses orientation_weight=10 to
                lock rotation more strictly near the home wrist-roll singularity:
                the ~16cm oak_l→finger lever amplifies oak_l rotation error into a
                grasp-point miss. The default 1 keeps position-only priority.
        """
        self.spec = spec
        self.joint_names = list(spec.joint_names)
        model_dir = str(model_dir) if model_dir else str(spec.model_dir)
        self.robot = placo.RobotWrapper(model_dir)

        # Hard IK limit overrides (enforced by enable_joint_limits below).
        for name, lo, hi in spec.joint_limits:
            self.robot.set_joint_limits(name, lo, hi)

        # Set up the IK solver
        self.solver = self.robot.make_solver()
        self.solver.mask_fbase(True)  # base is fixed
        self.solver.enable_joint_limits(True)
        self.solver.dt = 0.01

        # Mask non-arm joints so IK only moves the arm DOFs
        for dof in spec.masked_dofs:
            self.solver.mask_dof(dof)

        # Mimic couplings: hard gear task dq_mimic = ratio * dq_source, so the
        # solver moves each pair as one DoF (positions are synced in
        # _set_arm_joints whenever the joints are written).
        for mimic, source, ratio in spec.mimic_joints:
            gear = self.solver.add_gear_task()
            gear.set_gear(mimic, source, ratio)
            gear.configure(f"mimic_{mimic}", "hard", 1.0)

        # Small regularization keeps the QP full-rank (min-velocity solution).
        self.solver.add_regularization_task(1e-4)

        # Frame task on camera, with position weighted 100x higher than
        # orientation. Equal weighting (the previous default) caused the QP
        # to compromise — landing 30-200 mm off the position to better
        # match an orientation we may not actually reach. With position
        # priority, the solver nails position first and accepts whatever
        # orientation is achievable. Placo's FrameTask.configure takes
        # (name, type, position_weight, orientation_weight).
        self.robot.update_kinematics()
        cam = spec.camera_frame
        T_cam = self.robot.get_T_world_frame(cam)
        self._frame_task = self.solver.add_frame_task(cam, T_cam)
        self._frame_task.configure(cam, "soft", position_weight, orientation_weight)

        # Fixed offsets to the camera frame (the solver always tasks the camera),
        # so targets given in other frames can be converted to a camera target.
        T_grip = self.robot.get_T_world_frame(spec.gripper_frame)
        self._T_grip_to_cam = np.linalg.inv(T_grip) @ T_cam
        # The control pose: a model frame, or (virtual control frame) P =
        # control_base_frame @ control_offset. A control target converts to a
        # camera target through it. No offset: the same code path as before
        # the offset existed (bit-identical for the reBot).
        self._control_offset = (None if spec.control_offset is None
                                else np.array(spec.control_offset, dtype=float))
        self._T_oakl_to_cam = np.linalg.inv(self._world_control()) @ T_cam

    def _world_control(self) -> np.ndarray:
        """World pose of the control frame at the current robot state."""
        if self._control_offset is None:
            return self.robot.get_T_world_frame(self.spec.control_frame).copy()
        return self.robot.get_T_world_frame(self.spec.control_base_frame) @ self._control_offset

    def forward(self, joint_positions: np.ndarray, frame: str | None = None) -> np.ndarray:
        """Compute a frame's pose from arm joint positions.

        Args:
            joint_positions: array of arm joint angles (rad), one per
                `spec.joint_names`, in that order.
            frame: frame name to compute FK for (default: the spec's
                control frame). A virtual control frame returns P (base
                frame @ offset); every model frame, the base one included,
                returns its RAW pose.

        Returns:
            4x4 homogeneous transform (world -> frame).
        """
        if frame is None:
            frame = self.spec.control_frame
        self._set_arm_joints(joint_positions)
        self.robot.update_kinematics()
        if frame == self.spec.control_frame:
            return self._world_control()
        return self.robot.get_T_world_frame(frame).copy()

    def inverse(
        self,
        target_pose: np.ndarray,
        current_joint_positions: np.ndarray | None = None,
        n_iter: int = 500,
        frame: str | None = None,
    ) -> np.ndarray:
        """Solve IK for a target pose of the given frame.

        Args:
            target_pose: 4x4 homogeneous transform (world -> frame).
            current_joint_positions: optional starting config, one per
                `spec.joint_names`. If None, uses the robot's current state.
            n_iter: number of solver iterations.
            frame: which frame to target: the spec's camera, gripper or
                   control frame (default: control; for a virtual control
                   frame the target is P). Non-camera targets are
                   converted to camera targets internally. Any other name
                   raises ValueError: it used to be solved silently as a
                   CAMERA target (wrong IK for a stale spelling).

        Returns:
            array of arm joint angles (rad), one per `spec.joint_names`.
        """
        if frame is None:
            frame = self.spec.control_frame
        known = (self.spec.camera_frame, self.spec.gripper_frame, self.spec.control_frame)
        if frame not in known:
            raise ValueError(
                f"inverse(): frame {frame!r} is not one IK can target; use one "
                f"of the spec's frames {known} (camera, gripper, control).")
        if current_joint_positions is not None:
            self._set_arm_joints(current_joint_positions)
            self.robot.update_kinematics()

        # Convert a target given in another frame to the camera target the
        # solver tasks, using the fixed offset for that frame.
        if frame == self.spec.gripper_frame:
            cam_target = target_pose @ self._T_grip_to_cam
        elif frame == self.spec.control_frame:
            cam_target = target_pose @ self._T_oakl_to_cam
        else:
            cam_target = target_pose

        self._frame_task.T_world_frame = cam_target

        for _ in range(n_iter):
            self.solver.solve(True)
            self.robot.update_kinematics()

        return self.get_arm_joints()

    def _set_arm_joints(self, joint_positions) -> None:
        """Write the arm joints (spec order) and the coupled mimic joints."""
        for i, name in enumerate(self.joint_names):
            self.robot.set_joint(name, joint_positions[i])
        for mimic, source, ratio in self.spec.mimic_joints:
            self.robot.set_joint(mimic, ratio * self.robot.get_joint(source))

    def get_arm_joints(self) -> np.ndarray:
        """Read the current arm joint positions from the Placo model."""
        return np.array([self.robot.get_joint(name) for name in self.joint_names])
