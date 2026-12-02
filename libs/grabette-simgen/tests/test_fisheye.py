"""Full-frame fisheye: rendered points land where the KB8 model projects them."""
import cv2
import mujoco
import numpy as np
import pytest

from grabette_simgen import fisheye
from grabette_simgen.fisheye import FACE_DENSITY, FullFrameFisheye, layout, lens_blur_sigma
from grabette_simgen.realism import LENS_BLUR_PX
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


def _detail_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Camera `cam` looking down at a 5 cm checker table with boxes / spheres, lit with a
    shadow-casting light: edges, texture and shadows in every part of the fisheye frame."""
    objs = "".join(
        f'<geom type="{"box" if i % 2 else "sphere"}" size="0.03 0.02 0.04" pos="{x} {y} 0.04" '
        f'rgba="{0.2 + 0.1 * i} {0.8 - 0.1 * i} 0.3 1"/>'
        for i, (x, y) in enumerate([(0.1, 0.05), (-0.15, 0.1), (0.05, -0.2), (-0.1, -0.1), (0.3, 0.2), (-0.35, -0.3)]))
    xml = f"""<mujoco><visual><quality shadowsize="4096"/></visual>
      <asset><texture name="chk" type="2d" builtin="checker" rgb1="0.9 0.9 0.85" rgb2="0.2 0.25 0.3"
        width="512" height="512"/><material name="chk" texture="chk" texrepeat="20 20"/></asset>
      <worldbody><light pos="0.3 0.2 1.5" dir="-0.2 -0.1 -1" castshadow="true" diffuse="0.8 0.8 0.8"/>
        <geom type="plane" size="1 1 0.01" material="chk"/>{objs}
        <camera name="cam" pos="0 -0.05 0.25" xyaxes="1 0 0 0 0.9 0.44"/></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.mark.parametrize("path", ["gpu", "cpu"])
def test_gpu_post_matches_cpu_chain(path, monkeypatch):
    """The GPU remap -> blur -> gain equals cv2.remap -> cv2.GaussianBlur -> cv2.multiply (the
    pre-11c CPU chain) on the same rendered atlas within 8-bit rounding. "cpu": the fallback used
    where the GL context has no GLSL 3.30 (macOS), forced here so that it also runs on Linux."""
    if path == "cpu":
        monkeypatch.setattr(fisheye, "_glsl330", lambda GL: False)
    cam = default_rig().camera(W, H)
    model, data = _detail_scene()
    gain = np.dstack([np.linspace(0.6, 1.1, W, dtype=np.float32)[None].repeat(H, 0)] * 3) * [1.0, 0.97, 1.03]
    gain = gain.astype(np.float32)
    ff = FullFrameFisheye(model, model.camera("cam").id, mujoco.MjvOption(), cam, W, H, gain, 0.85)
    if path == "gpu" and ff._cpu_post:
        ff.close()
        pytest.skip("GL context without GLSL 3.30 (macOS): no GPU post-processing")
    img = ff.render(data)
    lay = ff.lay
    atlas = np.zeros((lay.atlas_h, lay.atlas_w, 3), np.uint8)
    mujoco.mjr_readPixels(atlas, None, mujoco.MjrRect(0, 0, lay.atlas_w, lay.atlas_h), ff._con)
    ff.close()
    ref = cv2.remap(atlas, lay.map_x, lay.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ref = cv2.multiply(cv2.GaussianBlur(ref, (0, 0), 0.85), gain, dtype=cv2.CV_8U)
    d = np.abs(img.astype(int) - ref)
    assert img.std() > 20                         # a detailed image, not a blank one
    # bilinear weights: 8-bit on the GPU vs 5-bit in cv2 -> a few 1-2 level differences at edges
    assert d.max() <= 2 and d.mean() < 0.1 and (d > 1).mean() < 1e-3, (d.max(), d.mean(), (d > 1).mean())


def test_cheaper_render_matches_previous():
    """Task 11c render (faces at FACE_DENSITY 0.5, lens_blur_sigma) vs the previous settings
    (density 1, LENS_BLUR_PX) on a fixed detailed scene, compared as the 480x360 training images
    see them (2x INTER_AREA): mean abs diff < 1 level, Laplacian sharpness within 10 %."""
    cam = default_rig().camera(W, H)
    model, data = _detail_scene()
    cid = model.camera("cam").id
    imgs = {}
    for name, d, s in (("new", FACE_DENSITY, lens_blur_sigma(LENS_BLUR_PX)), ("old", 1.0, LENS_BLUR_PX)):
        ff = FullFrameFisheye(model, cid, mujoco.MjvOption(), cam, W, H, None, s, d)
        imgs[name] = cv2.resize(ff.render(data), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        ff.close()
    assert FACE_DENSITY == 0.5
    lap = {k: cv2.Laplacian(cv2.cvtColor(v, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F).var()
           for k, v in imgs.items()}
    mad = np.abs(imgs["new"].astype(int) - imgs["old"]).mean()
    assert mad < 1.0 and abs(lap["new"] / lap["old"] - 1) < 0.10, (mad, lap)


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
