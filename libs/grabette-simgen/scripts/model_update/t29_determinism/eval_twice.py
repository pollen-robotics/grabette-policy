"""T29 probe E (finding 3): the arm_t23 replay eval (run_evals.py's) run twice in the same context,
then per-episode JSONs compared (wall_s excluded). Usage: python eval_twice.py OUT N_EPISODES [preload.so]
Runs the two evals one after the other (one render-capable job at a time)."""
import json
import os
import subprocess
import sys
from pathlib import Path

WT = Path("/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/arm-determinism")
TASK = WT / "libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray/task.yaml"
DATA = "/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/ceiling_v16_evalseeds_graspproj"
out, n = Path(sys.argv[1]), sys.argv[2]
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MUJOCO_GL="egl",
           __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json", PYTHONHASHSEED=os.environ.get("T29_HASHSEED", "0"))
if len(sys.argv) > 3:
    env["LD_PRELOAD"] = sys.argv[3]
    env["LD_LIBRARY_PATH"] = str(WT / ".venv/lib/python3.12/site-packages/cmeel.prefix/lib")
for run in ("a", "b"):
    cmd = ["nice", "-n", "10", str(WT / ".venv/bin/python"), "-c", "from grabette_simgen.cli import main; main()", "eval", str(TASK),
           "--replay", DATA, "--embodiment", "openarm", "--placement", "t23", "--episodes", n, "--video", "0",
           "--out", str(out / run)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd="/tmp")
    print(run, "exit", r.returncode, r.stderr[-400:] if r.returncode else "", flush=True)


def load(d):
    return {f.name: {k: v for k, v in json.loads(f.read_text()).items() if k != "wall_s"}
            for f in sorted((d / "episodes").glob("*.json"))}


a, b = load(out / "a"), load(out / "b")
same = sum(a[k] == b.get(k) for k in a)
worst = 0.0
for k in a:
    for m in ("track_pos_mm",):
        for s in ("p50", "max"):
            worst = max(worst, abs(a[k][m][s] - b[k][m][s]))
print(f"identical episodes {same}/{len(a)}; max |d track_pos_mm| {worst:.3g}")
