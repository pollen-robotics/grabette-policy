"""simgen eval with the per-seed placement correction disabled (diagnostic: a fixed real pedestal cannot be
moved per episode). The correction grid collapses to the nominal (+ a 1e-9 m / deg no-op candidate), so a
seed is placed at the nominal whenever its start is feasible, with or without the 0.1 rad margin (the
summary still counts the no-op candidate as "corrected").
Usage: nocorr_eval.py <simgen eval args...>, e.g.
  nocorr_eval.py TASK --replay $SD/pilot_v14_eye100_graspproj --episodes 100 --embodiment openarm
                 --control-frame pose --placement t23 --out DIR"""
import os
import sys

os.environ["MUJOCO_GL"] = "egl"
os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
from grabette_simgen.embodiments import openarm  # noqa: E402

openarm.CORRECTION_GRID, openarm.CORRECTION_DXY, openarm.CORRECTION_DPSI = 1, 1e-9, 1e-9
from grabette_simgen.cli import main  # noqa: E402

sys.exit(main(["eval", *sys.argv[1:]]))
