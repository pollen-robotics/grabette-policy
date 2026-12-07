"""S1 (#42) snapshot: the deterministic replays the model update can move.

Runs, each in its own niced, single-threaded process (at most min(4, ncpu - 6) at once,
no rendering: --video 0):
* floating   : floating Grabette replay of ceiling_v16_evalseeds_raw (20 evenly spaced episodes);
* arm_stored : OpenArm replay ceiling of ceiling_v16_evalseeds_graspproj (20 episodes),
               per-episode placements as recorded in the dataset (same bases before / after);
* arm_search : the same, every placement searched again (`search_driver.py`: the dataset's
               recorded placements ignored), so the placement search itself is compared;
* arm_t23    : the same on the nominal t23 placement (retarget.Retargeter.choose_delta).

Usage: <repo>/.venv/bin/python run_evals.py OUT_DIR [name ...]
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TASK = REPO / "libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray/task.yaml"
SIM = Path("/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data")
N = "20"

RUNS = {
    "floating": ["--replay", str(SIM / "ceiling_v16_evalseeds_raw"), "--embodiment", "floating"],
    "arm_stored": ["--replay", str(SIM / "ceiling_v16_evalseeds_graspproj"), "--embodiment", "openarm",
                   "--placement", "per_episode"],
    "arm_search": ["--replay", str(SIM / "ceiling_v16_evalseeds_graspproj"), "--embodiment", "openarm",
                   "--placement", "per_episode", "--search"],
    "arm_t23": ["--replay", str(SIM / "ceiling_v16_evalseeds_graspproj"), "--embodiment", "openarm",
                "--placement", "t23"],
}


def run(name: str, out: Path) -> int:
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MUJOCO_GL="egl",
               __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    args = list(RUNS[name])
    driver = [str(HERE / "search_driver.py")]
    if "--search" in args:
        args.remove("--search")
        driver.append("--search")
    cmd = ["nice", "-n", "10", sys.executable, *driver, "eval", str(TASK), *args,
           "--episodes", N, "--video", "0", "--out", str(out / name)]
    with open(out / f"{name}.log", "w") as log:
        return subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:] or list(RUNS)
    workers = max(1, min(4, (os.cpu_count() or 8) - 6))
    with ThreadPoolExecutor(workers) as ex:
        for name, rc in zip(names, ex.map(lambda n: run(n, out), names)):
            print(name, "exit", rc)


if __name__ == "__main__":
    main()
