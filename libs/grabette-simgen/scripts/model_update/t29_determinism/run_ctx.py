"""Run probe_ctx.py in fresh processes: N with PYTHONHASHSEED random, N with it fixed to 0.
Usage: python run_ctx.py N [extra env KEY=VAL ...]"""
import collections
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
N = int(sys.argv[1])
extra = dict(kv.split("=", 1) for kv in sys.argv[2:])
base = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MUJOCO_GL="egl",
            T29_TMP=HERE, **extra)
for label, hs in (("PYTHONHASHSEED=random", "random"), ("PYTHONHASHSEED=0", "0")):
    c = collections.Counter()
    for i in range(N):
        out = subprocess.run(["nice", "-n", "10", sys.executable, f"{HERE}/probe_ctx.py"],
                             env=dict(base, PYTHONHASHSEED=hs), capture_output=True, text=True, cwd="/tmp")
        line = [ln for ln in out.stdout.splitlines() if ln.startswith("order")]
        c[line[0] if line else "FAILED " + out.stderr[-300:]] += 1
    print(label, f"{N} runs:")
    for k, v in c.items():
        print("  ", v, "x", k)
