from pathlib import Path

import numpy as np
import pytest

import grabette_simgen
from grabette_simgen.frames import grasp_point_in_oak
from grabette_simgen.registry import SKILLS
from grabette_simgen.skills import SceneState, default_style, pick, place
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
CUBE_HALF = 0.0125


def _state(cube=(0.20, 0.05, 0.3), tray=(0.25, 0.22, -0.2)):
    spec = load_task(RED_CUBE)
    start = np.eye(4)
    start[2, 3] = 0.25
    return SceneState(poses={"cube": cube, "tray": tray}, objects=dict(spec.objects),
                      T_L=start, t=0.0)


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _heading(T):
    """Yaw of the gripper's approach axis (oak z) projected on the table."""
    z = T[:3, 2]
    return np.arctan2(z[1], z[0])


def _gc(T):
    return (T @ grasp_point_in_oak())[:3, 3]


def test_skills_registered():
    assert SKILLS["pick"] is pick and SKILLS["place"] is place


@pytest.mark.parametrize("yaw", [0.0, 0.3, -0.7, 1.4, 3.0])
def test_pick_waypoints_reach_grasp(yaw):
    """Last pick waypoint: gripper_center = cube centre + grasp offset (heading frame), 1 mm."""
    state = _state(cube=(0.20, 0.05, yaw))
    style = default_style()
    wps = pick(state, "cube", style)
    assert wps[0].t > state.t and all(a.t < b.t for a, b in zip(wps, wps[1:]))
    last = wps[-1].T_L
    # yaw follows the object yaw modulo the cube's 90 deg symmetry
    psi = _heading(last)
    k = (psi - yaw) / (np.pi / 2)
    assert abs(k - round(k)) < 1e-6
    centre = np.array([0.20, 0.05, CUBE_HALF])
    expected = centre + _rz(psi) @ np.asarray(style.grasp_offset_obj)
    assert np.linalg.norm(_gc(last) - expected) < 1e-3
    # the gripper ends closed on the cube
    assert "close" in [w.grip for w in wps]


def test_place_releases_above_target():
    """At the release waypoint the held cube sits over the tray centre, place_release_h above its floor."""
    state = _state()
    style = default_style()
    picked = pick(state, "cube", style)
    T_grasp = picked[-1].T_L
    state.T_L, state.t = T_grasp, picked[-1].t
    wps = place(state, "cube", "tray", style)
    assert wps[0].t > state.t and all(a.t < b.t for a, b in zip(wps, wps[1:]))
    release = next(w for w in wps if w.grip == "open")
    # the cube moves rigidly with the gripper (held pose unchanged)
    cube_pick = np.array([0.20, 0.05, CUBE_HALF])
    cube_now = cube_pick + (release.T_L[:3, 3] - T_grasp[:3, 3])
    np.testing.assert_allclose(release.T_L[:3, :3], T_grasp[:3, :3], atol=1e-9)
    tray = state.objects["tray"]
    np.testing.assert_allclose(cube_now[:2], [0.25, 0.22], atol=1e-3)
    assert abs(cube_now[2] - (tray.wall + CUBE_HALF + style.place_release_h)) < 1e-3
    # ends open, away from the cube
    assert wps[-1].grip in ("open", "hold")
    assert wps[-1].T_L[2, 3] > release.T_L[2, 3]
