"""Review: builds_one.py under allocator variants (fresh process each)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/arm-determinism/.venv/bin/python"
K = sys.argv[1]
arms = sys.argv[2:] or ["openarm"]
variants = [
    ("default", {}),
    ("tcache0", {"GLIBC_TUNABLES": "glibc.malloc.tcache_count=0"}),
    ("mxfast0", {"GLIBC_TUNABLES": "glibc.malloc.mxfast=0"}),
    ("tcache0+mxfast0", {"GLIBC_TUNABLES": "glibc.malloc.tcache_count=0:glibc.malloc.mxfast=0"}),
    ("jemalloc", {"LD_PRELOAD": "/usr/lib/libjemalloc.so.2"}),
    ("tcmalloc", {"LD_PRELOAD": "/usr/lib/libtcmalloc_minimal.so"}),
]
base = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
base.pop("GLIBC_TUNABLES", None)
base.pop("LD_PRELOAD", None)
for arm in arms:
    for name, extra in variants:
        r = subprocess.run(["nice", "-n", "10", PY, f"{HERE}/builds_one.py", K, arm], env=dict(base, **extra),
                           capture_output=True, text=True, cwd="/tmp")
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
        print(name, line[0] if line else f"rc {r.returncode} {r.stderr[-300:]}", flush=True)
