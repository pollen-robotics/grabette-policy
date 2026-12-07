"""T29 effect: the Task 27 ACT OpenArm eval (per_episode, searched, oak_l default, seeds 100000-99),
every package imported from an extracted TREE. Usage: python act_run.py TREE OUT"""
import os
import subprocess
import sys
from pathlib import Path

R = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2])
PKGS = [f"{R}/libs/grabette-simgen", f"{R}/robots/openarm/openarm_gripette_model", f"{R}/robots/openarm/openarm_gripette_simu",
        f"{R}/libs/gripette-core", f"{R}/libs/gripette-sim", f"{R}/robots/openarm/openarm_gripette"]
TASK = R / "libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray/task.yaml"
env = dict(os.environ, PYTHONPATH=":".join(PKGS), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MUJOCO_GL="egl", __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
out.parent.mkdir(parents=True, exist_ok=True)
cmd = ["nice", "-n", "10", sys.executable, "-c", "from grabette_simgen.cli import main; main()", "eval", str(TASK),
       "--embodiment", "openarm", "--checkpoint", "SteveNguyen/simgen-pilot-v16-500-act", "--episodes", "100",
       "--seed0", "100000", "--video", "0", "--out", str(out)]
with open(str(out) + ".log", "w") as log:
    rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd="/tmp").returncode
print("exit", rc)
