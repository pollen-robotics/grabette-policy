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

import functools
import os
import sys
import tempfile
import threading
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

# TEMPORARY WORKAROUND (Task 29), remove when upgrading placo: placo >= 0.9.24
# (rhoban/placo #34, commit fca3e4f) adds a solver's tasks to the QP in insertion
# order, which fixes this upstream. We are on 0.9.16 because 0.9.24+ needs
# pin 3.8 -> cmeel-boost 1.89 -> numpy >= 2.3, while lerobot caps numpy < 2.3
# (from its opencv-python-headless pin). With placo >= 0.9.24, drop
# solver_task_order, the lock, MAX_SOLVER_BUILDS and the rebuild loop in
# Kinematics.__init__, and keep creating the tasks in a fixed order.
#
# Bound on the solver rebuilds of Kinematics.__init__ looking for the canonical
# task order. A rebuild costs ~0.05 ms (the robot model is loaded once), so the
# bound is generous: under tcmalloc up to 185 builds were measured (Task 29).
MAX_SOLVER_BUILDS = 5000

# One fd-1 capture at a time in this process: two threads building Kinematics
# at once would otherwise save / restore each other's redirected fd 1.
_CAPTURE_LOCK = threading.Lock()


def solver_task_order(solver) -> list[str]:
    """Names of a placo KinematicsSolver's tasks in the order its solve() stacks
    them into the QP (placo 0.9.16: the std::set<Task*> address order).

    placo has no getter for it, but KinematicsSolver::dump_status() iterates the
    same set and prints one "  * <name> [<type>]" line per task to the C++
    stdout, so file descriptor 1 is captured around it (under a module lock;
    another thread's output to fd 1 during that call lands in the capture and
    is dropped). Needs fd 1 open (os.dup raises OSError otherwise). Note that
    dump_status also calls update() on every task, which solve() does anyway.
    Raises RuntimeError when the dump does not parse into exactly tasks_count()
    distinct names (another placo version / output format): never accept an
    order we could not read.
    """
    with _CAPTURE_LOCK:
        if sys.stdout is not None:
            sys.stdout.flush()
        saved = os.dup(1)
        with tempfile.TemporaryFile(mode="w+") as f:
            os.dup2(f.fileno(), 1)
            try:
                solver.dump_status()
            finally:
                os.dup2(saved, 1)
                os.close(saved)
            f.seek(0)
            text = f.read()
    names = [ln[4:].rsplit(" [", 1)[0] for ln in text.splitlines()
             if ln.startswith("  * ") and ln.endswith("]")]
    if len(names) != solver.tasks_count() or len(set(names)) != len(names):
        raise RuntimeError(
            f"solver_task_order: cannot read the placo task order (parsed {names}, "
            f"tasks_count {solver.tasks_count()}); placo {getattr(placo, '__version__', '?')} "
            f"dump_status format changed? See gripette_core.kinematics (Task 29).")
    return names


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

        self.robot.update_kinematics()
        cam = spec.camera_frame
        T_cam = self.robot.get_T_world_frame(cam)

        # The IK solver, its tasks in the canonical (name-sorted) QP order.
        # Why: placo (0.9.16) keeps a solver's tasks in a std::set<Task*>, i.e.
        # ordered by heap ADDRESS (kinematics_solver.h:513), and solve() stacks
        # them into the QP in that order (kinematics_solver.cpp:320), so the
        # floating-point sums of the QP depend on where the tasks happened to
        # be allocated. The same query then gets bit-different answers from
        # Kinematics built in different processes / install paths / heap
        # states (7-DOF redundancy and the placement search amplify those last
        # bits into other joint solutions and placements; Task 29). We cannot
        # choose addresses, so we rebuild the solver until its order is the
        # canonical one: name-sorted, the order a placo that sorted its tasks
        # by name would use. Rejected solvers are kept alive while rebuilding
        # (so the next tasks land at other addresses), then released.
        # placo constraints (std::set<Constraint*>, same issue) are not used here.
        # The tasks are also CREATED in that order (_make_solver). That only
        # raises the odds of a canonical build (first-try share measured at about
        # 3/20 to 16/20 depending on the allocator); the rebuild loop is still needed.
        rejected = []
        for _ in range(MAX_SOLVER_BUILDS):
            self.solver, self._cam_tasks = self._make_solver(spec, cam, T_cam, position_weight, orientation_weight)
            order = solver_task_order(self.solver)
            if order == sorted(order):
                break
            rejected.append((self.solver, self._cam_tasks))
        else:
            raise RuntimeError(
                f"Kinematics: placo put this solver's tasks in the QP in a non-canonical order "
                f"{order} on all {MAX_SOLVER_BUILDS} builds (placo < 0.9.24 orders them by heap "
                f"address). IK answers would then depend on the process's memory layout, so this "
                f"is refused. This workaround needs an allocator that eventually gives increasing "
                f"or reusable addresses: run with the standard glibc malloc (unset LD_PRELOAD="
                f"{os.environ.get('LD_PRELOAD', '')!r}, GLIBC_TUNABLES="
                f"{os.environ.get('GLIBC_TUNABLES', '')!r}) or upgrade placo (see gripette_core.kinematics).")
        del rejected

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

    def _make_solver(self, spec: ArmSpec, cam: str, T_cam, position_weight: float, orientation_weight: float):
        """A new placo solver on self.robot with the IK tasks; returns (solver, camera frame task)."""
        solver = self.robot.make_solver()
        solver.mask_fbase(True)  # base is fixed
        solver.enable_joint_limits(True)
        solver.dt = 0.01

        # Mask non-arm joints so IK only moves the arm DOFs
        for dof in spec.masked_dofs:
            solver.mask_dof(dof)

        # The tasks, by name. They are CREATED in name order (the canonical QP
        # order, see __init__). This only raises the odds that the address order
        # comes out canonical: the task types fall in different allocator size
        # classes, so their relative addresses also depend on where those lie,
        # and __init__ still rebuilds until the order is canonical.
        makers = {}

        # Mimic couplings: hard gear task dq_mimic = ratio * dq_source, so the
        # solver moves each pair as one DoF (positions are synced in
        # _set_arm_joints whenever the joints are written).
        def gear(mimic, source, ratio):
            task = solver.add_gear_task()
            task.set_gear(mimic, source, ratio)
            task.configure(f"mimic_{mimic}", "hard", 1.0)
            return task
        for mimic, source, ratio in spec.mimic_joints:
            makers[f"mimic_{mimic}"] = functools.partial(gear, mimic, source, ratio)

        # Small regularization keeps the QP full-rank (min-velocity solution).
        # placo names it "regularization".
        makers["regularization"] = functools.partial(solver.add_regularization_task, 1e-4)

        # Camera position + orientation tasks, with position weighted 100x
        # higher than orientation. Equal weighting (the previous default)
        # caused the QP to compromise — landing 30-200 mm off the position to
        # better match an orientation we may not actually reach. With position
        # priority, the solver nails position first and accepts whatever
        # orientation is achievable. These are exactly the two tasks placo's
        # FrameTask builds (same frame, targets, names <cam>_position /
        # <cam>_orientation, weights), created separately so their creation
        # order can follow their names (a FrameTask creates position first).
        def position():
            task = solver.add_position_task(cam, T_cam[:3, 3])
            task.configure(f"{cam}_position", "soft", position_weight)
            return task

        def orientation():
            task = solver.add_orientation_task(cam, T_cam[:3, :3])
            task.configure(f"{cam}_orientation", "soft", orientation_weight)
            return task
        makers[f"{cam}_position"] = position
        makers[f"{cam}_orientation"] = orientation

        tasks = {name: makers[name]() for name in sorted(makers)}
        return solver, (tasks[f"{cam}_position"], tasks[f"{cam}_orientation"])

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

        pos_task, ori_task = self._cam_tasks
        pos_task.target_world = cam_target[:3, 3]
        ori_task.R_world_frame = cam_target[:3, :3]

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
