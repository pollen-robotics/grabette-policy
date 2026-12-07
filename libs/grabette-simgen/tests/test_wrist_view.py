"""Task 11d: the wrist camera never sees the inside of the Grabette model.

Method (CPU, exact geometry): from the camera origin, cast the KB8 rays of a pixel grid
(the full-frame fisheye's rays, `rig.Rig.camera`) with mj_multiRay over the geom groups the
render draws (0-2), on the generated scene as rendered (`build_scene` -> edit_spec, `make_sim` ->
near plane). A camera pose is bad if
  (a) a ray's first gripper hit is a BACK face: the camera is inside a solid, or sees an open
      shell from inside;
  (b) a ray's first gripper hit is closer than the near clipping plane along that ray
      (WRIST_NEAR_M / the ray's component on its cube face's axis, fisheye.FACES): the plane
      would cut the surface open and show what is behind / inside it (the pre-11d navy patch);
  (c) the straight path from the nominal camera origin to the jittered one crosses a drawn
      gripper surface: the camera went through a wall;
  (d) more than MAX_NEW_SHARE of the rays see gripper surface that is hidden (occluded) from
      the nominal camera origin. Inside the housing cavity the camera sees the cavity's walls
      from the front, which (a) cannot tell from outside, and it can get there without crossing
      a drawn wall (c), through the lens opening of its own (hidden) module: seed 0 of pilot_v7.
Checked at the nominal mount, every measured unit mount (rig cam0 mounts), and the corners of
the task's jitter box (+-camera_jitter_m per axis x +-camera_rot_jitter_deg per axis) on
each mount, fingers open and closed.
"""
import itertools
from pathlib import Path

import mujoco
import numpy as np
import pytest

import grabette_simgen
from grabette_simgen import names  # noqa: E402
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.embodiments.floating import CAMERA_MODULE_MESH, WRIST_NEAR_M
from grabette_simgen.frames import WRIST_CAMERA, apply_cam0_mount
from grabette_simgen.randomize import sample_randomization
from grabette_simgen.sampling import SceneSample
from grabette_simgen.scene import build_scene
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
DRAWN = np.array([1, 1, 1, 0, 0, 0], np.uint8)     # geom groups the wrist render draws (mjvOption default)
STEP_PX = 8                                         # ray grid step at 960x720 (10800 rays)
OLD_JITTER_M, OLD_NEAR_M = 0.01, 0.020747           # pre-11d: task.yaml and znear 0.01 x extent 2.07 m
HIDDEN_TOL_M = 0.001        # (d): an occluder this close to the seen point is the same surface
# (d): share of the grid's rays that may see surface hidden from the nominal origin. A few mm of
# offset uncovers slivers beside silhouettes (the housing is 12 mm from the lens): up to ~1 % at
# +-2 mm (task-11d report); behind a wall most of the view is hidden surface (seed 0: 57 %).
MAX_NEW_SHARE = 0.02


def _setup() -> dict:
    spec = load_task(RED_CUBE)
    emb = get_embodiment("floating")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.diag([1.0, -1.0, -1.0]), [0.1, 0.0, 0.2]   # gripper down, 20 cm up
    scene = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.0)}, start_T_L=T, table_h0=0.2)
    model, idx = build_scene(spec, emb, scene, None)
    sim = emb.make_sim(model)                       # sets the near plane
    emb.reset(sim, scene)
    kb8 = emb.rig.camera(960, 720)
    u, v = np.meshgrid(np.arange(STEP_PX / 2, 960, STEP_PX), np.arange(STEP_PX / 2, 720, STEP_PX))
    rays = kb8.rays(np.c_[u.ravel(), v.ravel()])
    # each ray's component on the axis of the cube face that renders it (front +z, sides +-x, +-y)
    face = np.max(np.c_[rays[:, 2], np.abs(rays[:, 0]), np.abs(rays[:, 1])], axis=1)
    return dict(spec=spec, emb=emb, model=sim.model, data=sim.data, idx=idx, rays=rays, face=face, kb8=kb8,
                sim=sim)


@pytest.fixture(scope="module")
def setup():
    return _setup()


def _view_problems(s, offset, rot, near, q=(0.0, 0.0)) -> list[str]:
    """(a) / (b) / (c) of the module doc for one camera pose: offset (m, camera body frame, as
    randomize adds it to cam_pos), rot (rotvec deg, optical frame: a mount + jitter), finger q."""
    m, d = s["model"], s["data"]
    cam = m.camera(WRIST_CAMERA).id
    pos0, quat0 = m.cam_pos[cam].copy(), m.cam_quat[cam].copy()
    qadr = [m.joint(j).qposadr[0] for j in (names.PROXIMAL, names.DISTAL)]
    q0 = d.qpos[qadr].copy()
    try:
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)
        p_nom = d.cam_xpos[cam].copy()
        m.cam_pos[cam] = pos0 + np.asarray(offset)
        apply_cam0_mount(m, rot)
        mujoco.mj_forward(m, d)
        p = d.cam_xpos[cam].copy()
        R = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])     # optical axes in the world
        vec = s["rays"] @ R.T
        n = len(vec)
        gid, dist, nrm = np.zeros(n, np.int32), np.zeros(n), np.zeros(3 * n)
        mujoco.mj_multiRay(m, d, p, np.ascontiguousarray(vec).ravel(), DRAWN, 1, -1, gid, dist, nrm, n, 10.0)
        grip = (gid >= 0) & np.isin(m.geom_bodyid[np.maximum(gid, 0)], s["idx"].gripper_bodies)
        out = []
        back = grip & (np.einsum("ij,ij->i", nrm.reshape(n, 3), vec) > 0)
        if back.any():
            out.append(f"(a) {back.sum()} rays see a back face")
        cut = grip & (dist < near / s["face"])
        if cut.any():
            out.append(f"(b) {cut.sum()} rays hit the gripper inside the near plane (min {dist[cut].min() * 1e3:.1f} mm)")
        step = p - p_nom
        if np.linalg.norm(step) > 0:
            g = np.zeros(1, np.int32)
            x = mujoco.mj_ray(m, d, p_nom, step / np.linalg.norm(step), DRAWN, 1, -1, g, None)
            if 0 <= x < np.linalg.norm(step) and m.geom_bodyid[g[0]] in s["idx"].gripper_bodies:
                out.append(f"(c) the camera crossed a gripper surface {x * 1e3:.1f} mm from nominal")
            # (d) the gripper points it sees are not hidden from the nominal origin
            P = p + vec[grip] * dist[grip, None]
            to = P - p_nom
            L = np.linalg.norm(to, axis=1)
            to /= L[:, None]
            k = len(to)
            g2, d2 = np.zeros(k, np.int32), np.zeros(k)
            mujoco.mj_multiRay(m, d, p_nom, np.ascontiguousarray(to).ravel(), DRAWN, 1, -1, g2, d2, None, k, 10.0)
            hidden = (d2 >= 0) & (d2 < L - HIDDEN_TOL_M)
            if hidden.sum() > MAX_NEW_SHARE * n:
                out.append(f"(d) {hidden.sum()} rays see gripper surface hidden from the nominal camera")
        return out
    finally:
        m.cam_pos[cam], m.cam_quat[cam] = pos0, quat0
        d.qpos[qadr] = q0
        mujoco.mj_forward(m, d)


def _cases(s, jitter_m, rot_deg):
    """Nominal, every measured mount, and every jitter-box corner on every mount (nominal mount
    included when the rig has no measured one)."""
    mounts = [np.zeros(3)] + [np.asarray(r, float) for r in s["emb"].rig.cam0_mount_rotvec_deg.values()]
    yield np.zeros(3), np.zeros(3)
    for m in mounts[1:]:
        yield np.zeros(3), m
    for m in mounts[1:] or mounts:
        for sp, sr in itertools.product(itertools.product((-1, 1), repeat=3), repeat=2):
            yield jitter_m * np.array(sp), m + rot_deg * np.array(sr)


@pytest.mark.parametrize("q", [(0.0, 0.0), (-1.5707, 1.5707)], ids=["open", "closed"])
def test_camera_never_sees_inside_the_gripper(setup, q):
    s = setup
    cfg = s["spec"].environment.randomize
    m = s["model"]
    assert m.vis.map.znear * m.stat.extent == pytest.approx(WRIST_NEAR_M)          # make_sim's near plane
    module = [g for g in range(m.ngeom) if m.geom_dataid[g] >= 0 and m.mesh(m.geom_dataid[g]).name == CAMERA_MODULE_MESH]
    assert len(module) == 1 and not DRAWN[m.geom_group[module[0]]]                  # own module hidden
    bad = {}
    n = 0
    for off, rot in _cases(s, cfg.camera_jitter_m, cfg.camera_rot_jitter_deg):
        n += 1
        p = _view_problems(s, off, rot, WRIST_NEAR_M, q)
        if p:
            bad[(tuple(np.round(off * 1e3, 1)), tuple(np.round(rot, 2)))] = p
    assert n == 3 + 2 * 64
    assert not bad, bad


def test_old_setting_is_caught(setup):
    """The check catches the pre-11d defects: the 20.7 mm near plane at the nominal mount (the
    navy patch of every episode), and the +-1 cm position jitter (seed 0 of pilot_v7)."""
    s = setup
    assert any(p.startswith("(b)") for p in _view_problems(s, np.zeros(3), np.zeros(3), OLD_NEAR_M))
    cfg = s["spec"].environment.randomize
    bad = [off for off, rot in _cases(s, OLD_JITTER_M, cfg.camera_rot_jitter_deg)
           if _view_problems(s, off, rot, WRIST_NEAR_M)]
    assert bad
    # pilot_v7 / v8 seed 0's drawn camera (task-11d report): offset and mount + rotation jitter
    assert _view_problems(s, [0.006317, -0.009945, 0.007148], [-4.357, 0.385, -1.779], WRIST_NEAR_M)


def test_camera_jitter_range():
    """The task's position jitter is +-2 mm per axis (user ruling 2026-11-30), uniform, and the
    rotation is a measured unit mount + at most 1 deg per axis."""
    spec = load_task(RED_CUBE)
    cfg = spec.environment.randomize
    assert cfg.camera_jitter_m == 0.002 and cfg.camera_rot_jitter_deg == 1.0
    mounts = [np.asarray(r) for r in get_embodiment("floating").rig.cam0_mount_rotvec_deg.values()]
    scene = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.4)}, start_T_L=np.eye(4), table_h0=0.2)
    spec = spec.model_copy(update={"environment": spec.environment.model_copy(update={"randomize": cfg.model_copy(
        update={"textures": cfg.textures.model_copy(update={"table": "procedural", "floor": "procedural"})})})})
    J, R = [], []
    for seed in range(200):
        r = sample_randomization(spec.environment.randomize, scene, spec, np.random.default_rng(seed), mounts)
        J.append(r.camera_jitter)
        R.append(min(np.abs(r.camera_rot_deg - m).max() for m in mounts))
    J = np.array(J)
    assert np.abs(J).max() <= 0.002 and np.abs(J).max() > 0.0019           # the whole box is used
    assert np.abs(J.mean(0)).max() < 0.0003 and np.all(J.std(0) > 0.001)   # centred, uniform-like (2/sqrt(3) mm)
    assert max(R) <= 1.0 + 1e-9
