"""Run test_search_heap_layout_independent's probe (taken from the T29 worktree test file) against
an extracted TREE (all packages via PYTHONPATH), default vs each heap variant; prints SAME / DIFF
per seed. Usage: python heap_variants_on.py TREE"""
import os
import subprocess
import sys
from pathlib import Path

R = Path(sys.argv[1]).resolve()
WT = Path("/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/arm-determinism")
probe = (WT / "libs/grabette-simgen/tests/test_arm_reach.py").read_text().split('_HEAP_PROBE = """', 1)[1].split('"""', 1)[0]
PKGS = [f"{R}/libs/grabette-simgen", f"{R}/robots/openarm/openarm_gripette_model", f"{R}/robots/openarm/openarm_gripette_simu",
        f"{R}/libs/gripette-core", f"{R}/libs/gripette-sim", f"{R}/robots/openarm/openarm_gripette"]
base = dict(os.environ, PYTHONPATH=":".join(PKGS))
base.pop("GLIBC_TUNABLES", None)
base.pop("LD_PRELOAD", None)
variants = [("default", None, None),
            ("glibc_no_tcache_no_fastbins", "GLIBC_TUNABLES", "glibc.malloc.tcache_count=0:glibc.malloc.mxfast=0"),
            ("jemalloc", "LD_PRELOAD", "libjemalloc.so.2"), ("tcmalloc", "LD_PRELOAD", "libtcmalloc_minimal.so.4")]
if len(sys.argv) > 2:          # extra GLIBC_TUNABLES variants to try
    variants = variants[:1] + [(t, "GLIBC_TUNABLES", t) for t in sys.argv[2:]]
outs = {}
for name, var, value in variants:
    env = dict(base, **({var: value} if var else {}))
    r = subprocess.run(["nice", "-n", "10", sys.executable, "-c", probe, str(R / "libs/grabette-simgen/tests")],
                       env=env, capture_output=True, text=True, cwd="/tmp")
    outs[name] = r.stdout.splitlines()
    print(name, "rc", r.returncode, r.stderr[-300:] if r.returncode else "", flush=True)
for name in list(outs)[1:]:
    print(name, ["SAME" if a == b else "DIFF" for a, b in zip(outs["default"], outs[name])], len(outs[name]))
