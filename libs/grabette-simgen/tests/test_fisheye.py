"""Full-frame fisheye: rendered points land where the KB8 model projects them."""
import mujoco
import numpy as np
import pytest

from grabette_simgen.fisheye import FullFrameFisheye, layout
from grabette_simgen.rig import default_rig

W, H = 960, 720
DIST, RADIUS = 0.5, 0.004          # marker spheres: ~3 px image radius
# marker pixels: centre, front face, near the front / side seams, the side strips, and the
# corners (> 90 deg off-axis)
PIXELS = [(480, 360), (600, 400), (300, 250), (150, 360), (810, 360), (480, 100), (480, 650),
          (100, 100), (860, 620), (60, 680), (900, 50), (30, 360), (930, 360), (480, 20),
          (250, 600), (700, 150), (12, 12), (947, 707)]


def _model(points_opt: np.ndarray) -> mujoco.MjModel:
    """Camera `cam` at the origin with identity orientation (MuJoCo camera: looks along -z,
    y up; optical = diag(1, -1, -1) of it), white emissive spheres at the given optical-frame
    points, black background (no lights, no skybox)."""
    geoms = "".join(
        f'<geom type="sphere" size="{RADIUS}" pos="{p[0]} {-p[1]} {-p[2]}" material="white" '
        f'contype="0" conaffinity="0"/>' for p in points_opt)
    xml = f"""<mujoco><statistic extent="1" center="0 0 0"/>
      <visual><headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/></visual>
      <asset><material name="white" rgba="1 1 1 1" emission="1"/></asset>
      <worldbody><camera name="cam" pos="0 0 0"/>{geoms}</worldbody></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def _centroid(img: np.ndarray, uv: np.ndarray, half: int = 10) -> np.ndarray:
    u0, v0 = int(round(uv[0])), int(round(uv[1]))
    g = img[v0 - half:v0 + half + 1, u0 - half:u0 + half + 1].astype(float).mean(-1)
    g = np.where(g > 8, g, 0.0)
    ys, xs = np.mgrid[v0 - half:v0 + half + 1, u0 - half:u0 + half + 1]
    return np.array([(g * xs).sum() / g.sum(), (g * ys).sum() / g.sum()])


def test_projection_matches_kb8():
    cam = default_rig().camera(W, H)
    rays = cam.rays(np.array(PIXELS, float))
    th = np.arccos(rays[:, 2])
    assert np.degrees(th).max() > 90              # markers past 90 deg off-axis
    uv = cam.project(rays)
    model = _model(DIST * rays)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ff = FullFrameFisheye(model, model.camera("cam").id, mujoco.MjvOption(), cam, W, H)
    img = ff.render(data)
    ff.close()
    assert img.shape == (H, W, 3)
    err = np.array([_centroid(img, p) - p for p in uv])
    assert np.abs(err).max() < 0.5, np.c_[np.degrees(th), uv, err].round(2)


def test_layout_covers_full_frame():
    lay = layout(default_rig().camera(W, H), W, H)
    assert lay.theta_deg.max() > 90               # the lens sees past 90 deg in the corners
    assert {t.face for t in lay.tiles} == {"front", "right", "left", "down", "up"}
    # side faces are strips, not full faces
    for t in lay.tiles:
        if t.face != "front":
            assert (t.a1 - t.a0) * (t.b1 - t.b0) < 0.7 * 4
    assert (lay.map_x >= 0).all() and (lay.map_x <= lay.atlas_w - 1).all()
    assert (lay.map_y >= 0).all() and (lay.map_y <= lay.atlas_h - 1).all()


def test_gain_applied():
    cam = default_rig().camera(W, H)
    model = _model(np.array([[0.0, 0.0, DIST]]))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gain = np.full((H, W, 3), 0.5, np.float32)
    a = FullFrameFisheye(model, 0, mujoco.MjvOption(), cam, W, H)
    b = FullFrameFisheye(model, 0, mujoco.MjvOption(), cam, W, H, gain=gain)
    ia, ib = a.render(data).astype(int), b.render(data).astype(int)
    a.close()
    b.close()
    assert ia.max() > 200
    assert np.abs(ib - np.round(ia * 0.5)).max() <= 1
    with pytest.raises(ValueError):
        FullFrameFisheye(model, 0, mujoco.MjvOption(), cam, W, H, gain=gain[:10])
