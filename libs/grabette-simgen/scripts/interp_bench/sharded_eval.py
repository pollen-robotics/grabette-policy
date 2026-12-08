"""Task 34: the v16 P ACT OpenArm eval (seeds S0..S0+N-1) split in SHARDS parallel `simgen eval` processes (1 torch
thread each, nice 10), every package imported from an extracted TREE; then the shards' episode JSONs merged into
OUT/episodes (one run dir for the comparison scripts). ALPHA patches simeval_openarm.INTERP_ALPHA in each shard
(1.0 = no filter); MODE is --interp-mode (exp | ff2).
Usage: python sharded_eval.py TREE OUT MODE ALPHA [SHARDS=4] [S0=100000] [N=100]"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

R, OUT, MODE, ALPHA = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3], float(sys.argv[4])
SHARDS = int(sys.argv[5]) if len(sys.argv) > 5 else 4
S0 = int(sys.argv[6]) if len(sys.argv) > 6 else 100000
N = int(sys.argv[7]) if len(sys.argv) > 7 else 100
CKPT = "SteveNguyen/simgen-pilot-v16-500-act"
TASK = R / "libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray/task.yaml"
PKGS = [f"{R}/libs/grabette-simgen", f"{R}/robots/openarm/openarm_gripette_model", f"{R}/robots/openarm/openarm_gripette_simu",
        f"{R}/libs/gripette-core", f"{R}/libs/gripette-sim", f"{R}/robots/openarm/openarm_gripette"]
env = dict(os.environ, PYTHONPATH=":".join(PKGS), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MUJOCO_GL="egl", __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
# in each shard: 1 torch thread (the CLI asks for more), the interpolator alpha, then the CLI
CODE = ("import sys, torch; _s = torch.set_num_threads; torch.set_num_threads = lambda n: _s(1); "
        "from grabette_simgen import simeval_openarm; simeval_openarm.INTERP_ALPHA = float(sys.argv[1]); "
        "print('INTERP_ALPHA', simeval_openarm.INTERP_ALPHA, flush=True); sys.argv = ['simgen', *sys.argv[2:]]; "
        "from grabette_simgen.cli import main; main()")
if OUT.exists() and any(OUT.iterdir()):
    sys.exit(f"{OUT} is not empty: refusing to merge into stale episodes (use a new OUT)")
OUT.mkdir(parents=True, exist_ok=True)
per = -(-N // SHARDS)
procs = []
for k in range(SHARDS):
    s0, n = S0 + k * per, min(per, N - k * per)
    if n <= 0:
        continue
    out = OUT / f"shard{k}"
    log = open(OUT / f"shard{k}.log", "w")
    cmd = ["nice", "-n", "10", sys.executable, "-c", CODE, str(ALPHA), "eval", str(TASK), "--embodiment", "openarm",
           "--checkpoint", CKPT, "--episodes", str(n), "--seed0", str(s0), "--video", "0", "--out", str(out),
           "--interp-mode", MODE]
    procs.append((k, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd="/tmp"), log))
failed = []
for k, p, log in procs:
    p.wait()
    log.close()
    print(f"shard {k} exit {p.returncode}", flush=True)
    if p.returncode != 0:
        failed.append(k)
if failed:                         # no merged episodes/ dir: t34_chain will not count this run as done
    sys.exit(f"shards {failed} failed (see OUT/shard<k>.log): not merging")
# (per-episode "episode" indexes restart at 0 in every shard: key merged episodes on "seed")
ep = OUT / "episodes"
ep.mkdir(exist_ok=True)
for k, _, _ in procs:
    for f in (OUT / f"shard{k}" / "episodes").glob("*.json"):
        shutil.copy(f, ep / f.name)
print("merged", len(list(ep.glob("*.json"))), "episodes ->", ep)
