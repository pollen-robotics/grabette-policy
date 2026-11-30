"""Full-frame fisheye wrist camera (Task 11a): the rig's KB8 lens over the WHOLE image.

gripette-sim's FisheyeCamera renders ONE 130 deg pinhole and remaps it through KB8: the
corners of the real lens (up to ~95 deg off-axis with the rig calibration) stay black, and
the image centre is undersampled (pinhole f = 227 px vs the calibration's 512 px at
1296x972). Here the camera is rendered as up to 5 cube faces (front, right, left, down, up:
90 deg pinholes sharing the camera's position) into one offscreen atlas, read back once, and
remapped by ONE cv2.remap straight to the output size (no intermediate 1296x972 image, no
resize). Only the part of each face the lens needs is rendered (an off-centre frustum over
that part: the side faces are strips), at about one face pixel per output pixel at the
image centre (FACE_DENSITY).

The output pixel (u, v) of the KB8 camera at the output size (`rig.Rig.camera(w, h)`, the
calibration scaled as cv2.resize does: pixel centres aligned) sees the ray
`KB8Camera.rays((u, v))`; `test_fisheye` checks rendered points against the analytic
projection. Note: gripette-sim's `_build_fisheye_remap` puts the pinhole centre at W/2
where the pixel-centre convention gives (W - 1)/2, a constant ~0.8 px offset of its images
at 960x720 (Task 11a prototype report, section 4); gripette-sim is NOT changed, this module
does not have the offset.

Optional per-pixel `gain` (H, W, 3) float32 applied after the remap: the real lens vignette
and the tone match of the demo look (realism.camera_gain).
"""
import functools
import math
import weakref
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

from .rig import KB8Camera

# Cube faces in the camera's OPTICAL frame (x right, y down, z forward): (face x, face y,
# face z) as columns. Face coordinates: a = x/z (right), b = y/z (down), both in [-1, 1].
_E = np.eye(3)
FACES = {name: np.stack(axes, axis=1) for name, axes in {
    "front": (_E[0], _E[1], _E[2]),
    "right": (-_E[2], _E[1], _E[0]),
    "left": (_E[2], _E[1], -_E[0]),
    "down": (_E[0], -_E[2], _E[1]),
    "up": (_E[0], _E[2], -_E[1]),
}.items()}
FACE_DENSITY = 1.0     # face px per output px at the image centre (face focal = this x output fx)
TILE_MARGIN_PX = 2     # rendered beyond the needed region (bilinear taps stay inside a tile)


@dataclass(frozen=True)
class Tile:
    """One face's rendered region: face-normalized extents [a0, a1] x [b0, b1] (b down) in
    a w x h block at (x, y) of the atlas (rows top-down)."""
    face: str
    a0: float
    a1: float
    b0: float
    b1: float
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class Layout:
    tiles: tuple
    atlas_w: int
    atlas_h: int
    map_x: np.ndarray        # (H, W) float32 atlas column of each output pixel
    map_y: np.ndarray        # (H, W) float32 atlas row, BOTTOM-UP (as glReadPixels returns it)
    theta_deg: np.ndarray    # (H, W) off-axis angle of each output pixel's ray


def _pack(sizes: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int, int]:
    """Shelf packing of (w, h) blocks, tallest first: (positions, atlas w, atlas h)."""
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][1])
    limit = max(max(w for w, _ in sizes), math.ceil(1.3 * math.sqrt(sum(w * h for w, h in sizes))))
    pos, x, y, shelf_h, width = [None] * len(sizes), 0, 0, 0, 0
    for i in order:
        w, h = sizes[i]
        if x + w > limit:                      # next shelf
            x, y, shelf_h = 0, y + shelf_h, 0
        pos[i] = (x, y)
        x, shelf_h, width = x + w, max(shelf_h, h), max(width, x + w)
    return pos, width, y + shelf_h


@functools.lru_cache(maxsize=4)
def layout(cam: KB8Camera, width: int, height: int, density: float = FACE_DENSITY) -> Layout:
    """Tiles, atlas size and remap tables of the KB8 camera `cam` (already at the output
    size width x height). Cached: built once per process and camera (~0.5 s)."""
    v, u = np.mgrid[0:height, 0:width]
    rays = cam.rays(np.c_[u.ravel(), v.ravel()])
    names = list(FACES)
    local = np.stack([rays @ FACES[n] for n in names])          # (5, N, 3) face coords
    which = np.argmax(local[:, :, 2], axis=0)                   # the face the ray points into
    loc = local[which, np.arange(len(rays))]
    a, b = loc[:, 0] / loc[:, 2], loc[:, 1] / loc[:, 2]
    s = density * cam.fx                                        # face px per unit of a / b
    m = TILE_MARGIN_PX / s
    regions, sizes = [], []
    for i, n in enumerate(names):
        sel = which == i
        if not sel.any():
            continue
        b0, b1 = b[sel].min() - m, b[sel].max() + m
        a0, a1 = a[sel].min() - m, a[sel].max() + m
        w, h = math.ceil((a1 - a0) * s), math.ceil((b1 - b0) * s)
        # square pixels: MuJoCo sets the horizontal extent from the viewport aspect, so
        # the a range is widened (about its centre) to w / h x the b range
        ac, half = (a0 + a1) / 2, 0.5 * w / h * (b1 - b0)
        regions.append((i, n, ac - half, ac + half, b0, b1))
        sizes.append((w, h))
    pos, aw, ah = _pack(sizes)
    tiles = tuple(Tile(n, a0, a1, b0, b1, x, y, w, h)
                  for (i, n, a0, a1, b0, b1), (x, y), (w, h) in zip(regions, pos, sizes))
    map_x = np.zeros(len(rays), np.float32)
    map_y = np.zeros(len(rays), np.float32)
    for (i, *_), t in zip(regions, tiles):
        sel = which == i
        # pixel centres: column c of the tile spans a in [a0 + c da, a0 + (c+1) da]
        map_x[sel] = t.x + (a[sel] - t.a0) / (t.a1 - t.a0) * t.w - 0.5
        y_top = t.y + (b[sel] - t.b0) / (t.b1 - t.b0) * t.h - 0.5
        map_y[sel] = (ah - 1) - y_top                           # the read-back is bottom-up
    theta = np.degrees(np.arccos(np.clip(rays[:, 2], -1.0, 1.0)))
    return Layout(tiles, aw, ah, map_x.reshape(height, width), map_y.reshape(height, width),
                  theta.reshape(height, width))


class FullFrameFisheye:
    """Renders camera `cam_id` of (model, data) through the KB8 camera `cam` at width x height.

    Owns its GL context and MjrContext (the atlas exceeds the Simulation's 1296x972
    offscreen buffer; `model.vis.global_.offwidth/offheight` are raised to the atlas size
    if smaller). `opt`: the scene option (gripette-sim hides all site groups)."""

    def __init__(self, model: mujoco.MjModel, cam_id: int, opt: mujoco.MjvOption, cam: KB8Camera,
                 width: int, height: int, gain: np.ndarray | None = None, blur_px: float = 0.0):
        self.model, self.cam_id, self.opt = model, cam_id, opt
        self.width, self.height = width, height
        self.blur_px = float(blur_px)            # Gaussian sigma (output px) before the gain
        self.lay = layout(cam, width, height)
        if gain is not None and gain.shape != (height, width, 3):
            raise ValueError(f"gain shape {gain.shape} != {(height, width, 3)}")
        self.gain = None if gain is None else gain.astype(np.float32)
        g = model.vis.global_
        g.offwidth, g.offheight = max(g.offwidth, self.lay.atlas_w), max(g.offheight, self.lay.atlas_h)
        self._gl = mujoco.GLContext(self.lay.atlas_w, self.lay.atlas_h)
        self._gl.make_current()
        self._con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, self._con)
        self._scn = mujoco.MjvScene(model, maxgeom=10000)
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._cam.fixedcamid = cam_id
        self._pert = mujoco.MjvPerturb()
        self._atlas = np.zeros((self.lay.atlas_h, self.lay.atlas_w, 3), np.uint8)
        self._full = mujoco.MjrRect(0, 0, self.lay.atlas_w, self.lay.atlas_h)
        # GL viewports (origin bottom-left) of the tiles
        self._rects = [mujoco.MjrRect(t.x, self.lay.atlas_h - t.y - t.h, t.w, t.h) for t in self.lay.tiles]

    def render(self, data: mujoco.MjData) -> np.ndarray:
        """(height, width, 3) uint8 RGB image of the current state."""
        self._gl.make_current()
        mujoco.mjv_updateScene(self.model, data, self.opt, self._pert, self._cam,
                               mujoco.mjtCatBit.mjCAT_ALL.value, self._scn)
        c0 = self._scn.camera[0]
        fwd, up = np.array(c0.forward, float), np.array(c0.up, float)
        near = float(c0.frustum_near)
        M = np.stack([np.cross(fwd, up), -up, fwd], axis=1)     # optical axes in the world
        for t, rect in zip(self.lay.tiles, self._rects):
            F = M @ FACES[t.face]
            for c in self._scn.camera:                          # both (mono) eyes
                c.forward[:] = F[:, 2]
                c.up[:] = -F[:, 1]
                c.frustum_center = near * (t.a0 + t.a1) / 2
                c.frustum_width = near * (t.a1 - t.a0) / 2
                c.frustum_bottom, c.frustum_top = -near * t.b1, -near * t.b0   # b is down
            mujoco.mjr_render(rect, self._scn, self._con)
        mujoco.mjr_readPixels(self._atlas, None, self._full, self._con)
        img = cv2.remap(self._atlas, self.lay.map_x, self.lay.map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if self.blur_px > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur_px)
        if self.gain is not None:
            img = cv2.multiply(img, self.gain, dtype=cv2.CV_8U)
        return img

    def close(self) -> None:
        if self._gl is not None:
            self._con.free()
            self._gl.free()
            self._gl = None


def install(sim, cam: KB8Camera, width: int, height: int, gain=None, blur_px: float = 0.0) -> None:
    """Replace `sim.render_camera` (gripette_sim Simulation, this instance only) by the
    full-frame fisheye of its wrist camera (`sim._cam_id`, `sim._cam_opt`), created at the
    first call (a run that never renders creates no GL context) and then kept on
    `sim.full_frame` (None before). gain: None, an array or a callable returning one (also
    deferred). blur_px: lens / sensor softness, a Gaussian sigma in output pixels."""
    # the closure must not reference `sim` (a sim -> closure -> sim cycle keeps every
    # episode's GL contexts alive until a full garbage collection)
    model, data, cam_id, opt = sim.model, sim.data, sim._cam_id, sim._cam_opt
    state, sim_ref = {"ff": None}, weakref.ref(sim)

    def render_camera(out_size: tuple[int, int] | None = None) -> np.ndarray:
        if state["ff"] is None:
            g = gain() if callable(gain) else gain
            state["ff"] = FullFrameFisheye(model, cam_id, opt, cam, width, height, g, blur_px)
            if (s := sim_ref()) is not None:
                s.full_frame = state["ff"]
        img = state["ff"].render(data)
        if out_size is not None and tuple(out_size) != (width, height):
            img = cv2.resize(img, tuple(out_size), interpolation=cv2.INTER_AREA)
        return img

    sim.render_camera = render_camera
    sim.full_frame = None
