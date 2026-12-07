"""T29 effect: OpenArm replay ceilings of a dataset, every package imported from an extracted TREE
(parent and children via PYTHONPATH), runs in parallel (<= 4, niced, 1 thread).
Usage: python effect_runs.py TREE DATASET N OUT run [run ...]   runs: arm_stored arm_t23 arm_search"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(sys.argv[1]).resolve()
data, n, out = sys.argv[2], sys.argv[3], Path(sys.argv[4])
names = sys.argv[5:]
PKGS = [f"{R}/libs/grabette-simgen", f"{R}/robots/openarm/openarm_gripette_model", f"{R}/robots/openarm/openarm_gripette_simu",
        f"{R}/libs/gripette-core", f"{R}/libs/gripette-sim", f"{R}/robots/openarm/openarm_gripette"]
TASK = R / "libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray/task.yaml"
DRIVER = R / "libs/grabette-simgen/scripts/model_update/search_driver.py"
RUNS = {"arm_stored": ["--placement", "per_episode"], "arm_search": ["--placement", "per_episode"],
        "arm_t23": ["--placement", "t23"]}
env = dict(os.environ, PYTHONPATH=":".join(PKGS), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MUJOCO_GL="egl", __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
check = subprocess.run([sys.executable, "-c", "import grabette_simgen, gripette_core; print(grabette_simgen.__file__, gripette_core.__file__)"],
                       env=env, capture_output=True, text=True, cwd="/tmp")
assert check.stdout.count(str(R)) == 2, check.stdout + check.stderr
out.mkdir(parents=True, exist_ok=True)


def run(name):
    cmd = ["nice", "-n", "10", sys.executable, str(DRIVER), *(["--search"] if name == "arm_search" else []), "eval",
           str(TASK), "--replay", data, "--embodiment", "openarm", *RUNS[name], "--episodes", n, "--video", "0",
           "--out", str(out / name)]
    with open(out / f"{name}.log", "w") as log:
        return subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd="/tmp").returncode


with ThreadPoolExecutor(min(4, len(names))) as ex:
    for name, rc in zip(names, ex.map(run, names)):
        print(name, "exit", rc, flush=True)
