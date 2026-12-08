"""Sensitivity of the install probe to malloc tunables, on tree REPO.
Usage: python tunables_on.py REPO"""
import os
import subprocess
import sys
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
wt = Path("/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/arm-determinism")
probe = (wt / "libs/grabette-simgen/tests/test_arm_reach.py").read_text().split('_INSTALL_PROBE = """', 1)[1].split('"""', 1)[0]
projects = ["libs/grabette-simgen", "libs/gripette-core", "libs/gripette-sim", "robots/openarm/openarm_gripette",
            "robots/openarm/openarm_gripette_model", "robots/openarm/openarm_gripette_simu"]
base = dict(os.environ, PYTHONPATH=":".join(str(repo / p) for p in projects))
base.pop("GLIBC_TUNABLES", None)
variants = ["", "glibc.malloc.tcache_count=0", "glibc.malloc.mxfast=0", "glibc.malloc.top_pad=4194304"]
outs = {}
for v in variants:
    env = dict(base, **({"GLIBC_TUNABLES": v} if v else {}))
    r = subprocess.run([sys.executable, "-c", probe, str(repo)], env=env, capture_output=True, text=True, cwd="/tmp")
    outs[v] = r.stdout.splitlines()
    print(repr(v), "rc", r.returncode, r.stderr[-300:] if r.returncode else "", flush=True)
ref = outs[""]
for v in variants[1:]:
    print(repr(v), ["SAME" if a == b else "DIFF" for a, b in zip(ref, outs[v])])
