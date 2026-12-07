"""Full-frame fisheye wrist camera (Task 11a): the rig's KB8 lens over the WHOLE image.

gripette-sim's FisheyeCamera renders ONE 130 deg pinhole and remaps it through KB8: the
corners of the real lens (up to ~95 deg off-axis with the rig calibration) stay black, and
the image centre is undersampled (pinhole f = 227 px vs the calibration's 512 px at
1296x972). Here the camera is rendered as up to 5 cube faces (front, right, left, down, up:
90 deg pinholes sharing the camera's position) into one offscreen atlas and remapped ONCE
straight to the output size (no intermediate 1296x972 image, no resize); since Task 11c the
remap, lens blur and gain run on the GPU and only the output image is read back. Only the part of each face the lens needs is rendered (an off-centre frustum over
that part: the side faces are strips), at FACE_DENSITY face pixels per output pixel at the
image centre (0.5 since Task 11c: one face pixel per pixel of the 480x360 training images).

The output pixel (u, v) of the KB8 camera at the output size (`rig.Rig.camera(w, h)`, the
calibration scaled as cv2.resize does: pixel centres aligned) sees the ray
`KB8Camera.rays((u, v))`; `test_fisheye` checks rendered points against the analytic
projection. Note: gripette-sim's `_build_fisheye_remap` puts the pinhole centre at W/2
where the pixel-centre convention gives (W - 1)/2, a constant ~0.8 px offset of its images
at 960x720 (Task 11a prototype report, section 4); gripette-sim is NOT changed, this module
does not have the offset.

Optional per-pixel `gain` (H, W, 3) float32 applied after the remap and blur: the real lens vignette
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
# Face px per output px at the image centre (face focal = this x output fx). Sampling argument
# (Task 11c): the dataset that trains is the 960x720 render downscaled 2x (Task 14 resize, 480x360),
# so nothing above the 480x360 Nyquist frequency survives; 0.5 face px per 960x720 px is one
# face px per final px at the centre, and more off-axis (the cube faces are pinholes: 0.55-0.8
# face px per output px in every direction from 30 deg out, `scratchpad t11c/layout_info.py`).
# The faces are then 4x fewer pixels than at 1.0 (atlas 811x538 instead of 1608x1068 at 960x720).
# Coarser faces smooth the image more (bilinear taps + pixel footprint), which `lens_blur_sigma`
# takes out of the lens blur.
FACE_DENSITY = 0.5
TILE_MARGIN_PX = 2     # rendered beyond the needed region (bilinear taps stay inside a tile)
# Smoothing of a rendered face (variance, in face px^2) by the bilinear remap (a triangle
# kernel: 1/6). realism.LENS_BLUR_PX was calibrated on density-1 renders. Check (task-11c report,
# scratchpad t11c/bench_render.py, 140 states of 7 seeds, final 480x360 frames): at density 0.5
# sigma 0.85 gives the density-1 sharpness x 1.03, sigma 0.68 (bilinear + a pixel box, 1/4) x 1.19.
FACE_SMOOTHING_VAR = 1 / 6


def lens_blur_sigma(lens_px: float, density: float = FACE_DENSITY) -> float:
    """Gaussian sigma (output px) to apply after the remap so that a render at `density` is as
    soft as a density-1 render blurred by `lens_px`: the extra variance of the coarser faces
    (FACE_SMOOTHING_VAR x (1/density^2 - 1), at the image centre) is taken out."""
    extra = FACE_SMOOTHING_VAR * (1.0 / density ** 2 - 1.0)
    return math.sqrt(max(0.0, lens_px ** 2 - extra))


# --- post-processing on the GPU (Task 11c) ---------------------------------------------------
# The remap, lens blur and gain at the output size were ~4.8 of the 7.7 ms of a 960x720 frame on
# the CPU (task-11c report); on the GPU they cost ~nothing and only the output image is read back.
# Three full-screen passes: remap -> horizontal blur -> vertical blur x gain.
_MAX_RADIUS = 15                     # Gaussian kernel radius limit (w[] below)
_FULLSCREEN_VS = """#version 330
void main() {   // one triangle covering the viewport
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}"""
_REMAP_FS = """#version 330
uniform sampler2D atlas;   // the atlas, bottom-up as map_y indexes it
uniform sampler2D maps;    // atlas (x, y) of each output pixel (map_x, map_y)
out vec4 o;
void main() {
    vec2 m = texelFetch(maps, ivec2(gl_FragCoord.xy), 0).xy;
    // bilinear with pixel centres at integer coordinates (cv2.remap INTER_LINEAR), 8-bit rounded
    o = vec4(round(255.0 * texture(atlas, (m + 0.5) / vec2(textureSize(atlas, 0))).rgb), 1.0);
}"""
_BLUR_FS = """#version 330
uniform sampler2D src;
uniform sampler2D gain;    // per-pixel gain (vertical pass)
uniform ivec2 dir;         // (1, 0): horizontal pass, (0, 1): vertical pass
uniform int r;             // kernel radius
uniform float w[31];       // kernel weights w[0 .. 2r]
uniform bool last;         // the vertical pass: 8-bit rounding, x gain, 8-bit rounding
out vec4 o;
int reflect101(int i, int n) { i = abs(i); return i < n ? i : 2 * n - 2 - i; }   // cv2's border
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy), n = textureSize(src, 0);
    vec3 s = vec3(0.0);
    for (int k = -r; k <= r; ++k) {
        ivec2 q = p + k * dir;
        s += w[k + r] * texelFetch(src, ivec2(reflect101(q.x, n.x), reflect101(q.y, n.y)), 0).rgb;
    }
    if (last)
        s = clamp(round(round(s) * texelFetch(gain, p, 0).rgb), 0.0, 255.0) / 255.0;
    o = vec4(s, 1.0);
}"""


def _texture(GL, w: int, h: int, fmt: tuple, filt) -> int:
    """2D texture w x h; fmt = (internal format, format, type, data or None)."""
    t = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, t)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, fmt[0], w, h, 0, fmt[1], fmt[2], fmt[3])
    for k, v in ((GL.GL_TEXTURE_MIN_FILTER, filt), (GL.GL_TEXTURE_MAG_FILTER, filt),
                 (GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE), (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)):
        GL.glTexParameteri(GL.GL_TEXTURE_2D, k, v)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return t


def _glsl330(GL) -> bool:
    """True if the current GL context compiles the `#version 330` shaders above. macOS only
    gives MuJoCo a legacy 2.1 context (GLSL 1.20): the post-processing then runs on the CPU."""
    major, minor = GL.glGetString(GL.GL_SHADING_LANGUAGE_VERSION).decode().split()[0].split(".")[:2]
    return (int(major), int(minor)) >= (3, 30)


def _framebuffer(GL, tex: int) -> int:
    f = GL.glGenFramebuffers(1)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, f)
    GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, tex, 0)
    if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError("fisheye post-processing framebuffer incomplete")
    return f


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
                 width: int, height: int, gain: np.ndarray | None = None, blur_px: float = 0.0,
                 density: float | None = None):
        self.model, self.cam_id, self.opt = model, cam_id, opt
        self.width, self.height = width, height
        self.blur_px = float(blur_px)            # Gaussian sigma (output px) before the gain
        # density None = FACE_DENSITY (the cached layout camera_gain also uses)
        self.lay = layout(cam, width, height) if density is None else layout(cam, width, height, density)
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
        # GL viewports (origin bottom-left) of the tiles
        self._rects = [mujoco.MjrRect(t.x, self.lay.atlas_h - t.y - t.h, t.w, t.h) for t in self.lay.tiles]
        self._init_post()

    def _init_post(self) -> None:
        """GL objects of the post-processing on the GPU (Task 11c): the atlas texture (MuJoCo's
        offscreen buffer is copied into it), the remap table, the gain, the intermediate
        images and the two programs (see _REMAP_FS / _BLUR_FS). None without GLSL 3.30
        (macOS): the post-processing then runs on the CPU (_post_cpu)."""
        from OpenGL import GL
        from OpenGL.GL.shaders import compileProgram, compileShader
        self._GL = GL
        self._cpu_post = not _glsl330(GL)
        if self._cpu_post:
            return
        W, H, aw, ah = self.width, self.height, self.lay.atlas_w, self.lay.atlas_h
        maps = np.dstack([self.lay.map_x, self.lay.map_y]).astype(np.float32)
        gain = np.ones((H, W, 3), np.float32) if self.gain is None else self.gain
        f32 = (GL.GL_RGBA32F, GL.GL_RGBA, GL.GL_FLOAT, None)
        self._tex = {   # name: texture (row 0 = the first numpy row; the atlas: bottom-up, as map_y)
            "atlas": _texture(GL, aw, ah, (GL.GL_RGBA8, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None), GL.GL_LINEAR),
            "maps": _texture(GL, W, H, (GL.GL_RG32F, GL.GL_RG, GL.GL_FLOAT, maps), GL.GL_NEAREST),
            "gain": _texture(GL, W, H, (GL.GL_RGB32F, GL.GL_RGB, GL.GL_FLOAT, gain), GL.GL_NEAREST),
            "remapped": _texture(GL, W, H, f32, GL.GL_NEAREST),
            "blurred_x": _texture(GL, W, H, f32, GL.GL_NEAREST),
            "out": _texture(GL, W, H, (GL.GL_RGBA8, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None), GL.GL_NEAREST),
        }
        self._fbo = {k: _framebuffer(GL, self._tex[k]) for k in ("atlas", "remapped", "blurred_x", "out")}
        vs = compileShader(_FULLSCREEN_VS, GL.GL_VERTEX_SHADER)
        self._prog_remap = compileProgram(vs, compileShader(_REMAP_FS, GL.GL_FRAGMENT_SHADER), validate=False)
        self._prog_blur = compileProgram(vs, compileShader(_BLUR_FS, GL.GL_FRAGMENT_SHADER), validate=False)
        self._vao = GL.glGenVertexArrays(1)
        # cv2.GaussianBlur's kernel for 8-bit images: size round(6 sigma + 1) | 1, its weights
        k = int(round(self.blur_px * 6 + 1)) | 1 if self.blur_px > 0 else 1
        w = cv2.getGaussianKernel(k, self.blur_px, cv2.CV_64F).ravel() if k > 1 else np.ones(1)
        if k > 2 * _MAX_RADIUS + 1:
            raise ValueError(f"blur_px {self.blur_px} needs a kernel radius > {_MAX_RADIUS}")
        GL.glUseProgram(self._prog_remap)
        GL.glUniform1i(GL.glGetUniformLocation(self._prog_remap, "atlas"), 0)
        GL.glUniform1i(GL.glGetUniformLocation(self._prog_remap, "maps"), 1)
        GL.glUseProgram(self._prog_blur)
        GL.glUniform1i(GL.glGetUniformLocation(self._prog_blur, "src"), 0)
        GL.glUniform1i(GL.glGetUniformLocation(self._prog_blur, "gain"), 1)
        GL.glUniform1i(GL.glGetUniformLocation(self._prog_blur, "r"), k // 2)
        GL.glUniform1fv(GL.glGetUniformLocation(self._prog_blur, "w"), k, w.astype(np.float32))
        self._loc_dir = GL.glGetUniformLocation(self._prog_blur, "dir")
        self._loc_last = GL.glGetUniformLocation(self._prog_blur, "last")
        GL.glUseProgram(0)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, self._con)

    def _post(self) -> np.ndarray:
        """MuJoCo's offscreen atlas -> (height, width, 3) uint8: remap (bilinear), Gaussian blur
        (blur_px), gain, on the GPU; one read-back of the output image. Same arithmetic as the
        CPU chain cv2.remap(INTER_LINEAR) -> cv2.GaussianBlur -> cv2.multiply(gain) (8-bit
        rounding after the remap, the blur and the gain); test_fisheye compares the two."""
        if self._cpu_post:
            return self._post_cpu()
        GL, W, H = self._GL, self.width, self.height
        aw, ah = self.lay.atlas_w, self.lay.atlas_h
        GL.glPushAttrib(GL.GL_ENABLE_BIT | GL.GL_VIEWPORT_BIT | GL.GL_COLOR_BUFFER_BIT)
        for cap in (GL.GL_DEPTH_TEST, GL.GL_BLEND, GL.GL_CULL_FACE, GL.GL_SCISSOR_TEST, GL.GL_STENCIL_TEST):
            GL.glDisable(cap)
        # resolve MuJoCo's (multisampled) offscreen buffer into the atlas texture
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._con.offFBO)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self._fbo["atlas"])
        GL.glBlitFramebuffer(0, 0, aw, ah, 0, 0, aw, ah, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
        GL.glViewport(0, 0, W, H)
        GL.glBindVertexArray(self._vao)
        passes = ((self._prog_remap, "remapped", ("atlas", "maps"), None),
                  (self._prog_blur, "blurred_x", ("remapped",), (1, 0)),
                  (self._prog_blur, "out", ("blurred_x", "gain"), (0, 1)))
        for prog, dst, srcs, d in passes:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo[dst])
            GL.glUseProgram(prog)
            if d is not None:
                GL.glUniform2i(self._loc_dir, *d)
                GL.glUniform1i(self._loc_last, int(dst == "out"))
            for unit, name in enumerate(srcs):
                GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex[name])
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._fbo["out"])
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
        align = GL.glGetIntegerv(GL.GL_PACK_ALIGNMENT)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        img = np.empty((H, W, 3), np.uint8)
        GL.glReadPixels(0, 0, W, H, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, img)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, align)
        # back to MuJoCo's state: no program / vertex array / textures of ours, its framebuffer
        GL.glUseProgram(0)
        GL.glBindVertexArray(0)
        for unit in (1, 0):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glPopAttrib()
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, self._con)
        return img

    def _post_cpu(self) -> np.ndarray:
        """_post on the CPU, for GL contexts without GLSL 3.30 (macOS): the atlas is read back
        and goes through the cv2 chain the GPU path reproduces (~3 ms per frame at 960x720)."""
        aw, ah = self.lay.atlas_w, self.lay.atlas_h
        atlas = np.empty((ah, aw, 3), np.uint8)        # bottom-up rows, as map_y
        mujoco.mjr_readPixels(atlas, None, mujoco.MjrRect(0, 0, aw, ah), self._con)
        img = cv2.remap(atlas, self.lay.map_x, self.lay.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if self.blur_px > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur_px)
        if self.gain is not None:
            img = cv2.multiply(img, self.gain, dtype=cv2.CV_8U)
        return img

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
        return self._post()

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
    deferred). blur_px: lens / sensor softness, a Gaussian sigma in output pixels of a
    density-1 render (the coarser faces' own smoothing is taken out: lens_blur_sigma)."""
    # the closure must not reference `sim` (a sim -> closure -> sim cycle keeps every
    # episode's GL contexts alive until a full garbage collection)
    model, data, cam_id, opt = sim.model, sim.data, sim._cam_id, sim._cam_opt
    state, sim_ref = {"ff": None}, weakref.ref(sim)

    def render_camera(out_size: tuple[int, int] | None = None) -> np.ndarray:
        if state["ff"] is None:
            g = gain() if callable(gain) else gain
            state["ff"] = FullFrameFisheye(model, cam_id, opt, cam, width, height, g,
                                           lens_blur_sigma(blur_px) if blur_px > 0 else 0.0)
            if (s := sim_ref()) is not None:
                s.full_frame = state["ff"]
        img = state["ff"].render(data)
        if out_size is not None and tuple(out_size) != (width, height):
            img = cv2.resize(img, tuple(out_size), interpolation=cv2.INTER_AREA)
        return img

    sim.render_camera = render_camera
    sim.full_frame = None
