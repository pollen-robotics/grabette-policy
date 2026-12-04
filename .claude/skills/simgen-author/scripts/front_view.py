"""Eye-check video: wrist view | third-person view of generated episodes, side by side.

Usage: python front_view.py <task dir> <object name> <out dir> <seed> [<seed> ...]
Replays `simgen generate`'s episodes (same seeds -> same episodes, floating gripper) with
simeval's external camera (0.75 m, 30 deg above, azimuth 150) aimed at <object name>.
Writes seedNNN.mp4 per seed and all.mp4. Shows a floating object or a wrong grasp at once.
"""
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.grounding import load_grounding
from grabette_simgen.runner import run_episode
from grabette_simgen.spec import load_task

H, W = 360, 480
task, obj, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
seeds = [int(s) for s in sys.argv[4:]]
out.mkdir(parents=True, exist_ok=True)
spec = load_task(task)
g = load_grounding(task, spec)
emb = get_embodiment("floating", rig=g.rig)
inner = emb.execute


def execute(sim, plan, record_cb=None, *, render=True):
    """The embodiment's own loop, plus one external frame per recorded wrist frame."""
    m = sim.model
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, W)
    m.vis.global_.offheight = max(m.vis.global_.offheight, H)
    ren = mujoco.Renderer(m, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 0.75, -30.0, 150.0
    body = m.body(obj).id
    ext = []

    def cb(k, s):
        if record_cb is not None:
            record_cb(k, s)
        cam.lookat[:] = s.data.xpos[body] + [0, 0, 0.05]
        ren.update_scene(s.data, camera=cam)
        ext.append(ren.render().copy())

    rec = inner(sim, plan, cb, render=render)
    execute.last = (rec.images, ext)
    return rec


emb.execute = execute
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
both = cv2.VideoWriter(str(out / "all.mp4"), fourcc, 30, (2 * W, H))
for seed in seeds:
    _, ok, info = run_episode(spec, emb, seed, grounding=g, render=True)
    one = cv2.VideoWriter(str(out / f"seed{seed:03d}.mp4"), fourcc, 30, (2 * W, H))
    for a, b in zip(*execute.last):
        f = cv2.cvtColor(np.concatenate([cv2.resize(np.asarray(a), (W, H)), b], axis=1), cv2.COLOR_RGB2BGR)
        cv2.putText(f, f"seed {seed} {'ok' if ok else info['reason']}", (W + 10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        one.write(f)
        both.write(f)
    one.release()
    print(seed, ok, info["reason"], flush=True)
both.release()
