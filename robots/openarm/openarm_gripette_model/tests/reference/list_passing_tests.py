"""Record which tests pass in every package the OpenArm rename can touch.

Part of the issue #42 reference snapshot: run before and after the rename, the
two JSON files must list the same passing tests (modulo tests added by the
rename itself). Each suite runs in its own pytest process, single-threaded and
niced, in the workspace venv (a superset of each package's CI lane env).

Usage (from anywhere):
    uv run --directory <repo> python \
        robots/openarm/openarm_gripette_model/tests/reference/list_passing_tests.py OUT.json
"""

import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]

# Suites that import OpenArm or the shared Gripette libraries, or use the
# shared names (`proximal` / `distal`). Paths relative to the repo root.
SUITES = [
    "libs/gripette-core/tests",
    "libs/gripette-sim/tests",
    "libs/grabette-dataset-tools/tests",
    "robots/openarm/openarm_gripette_model/tests",
    "robots/openarm/openarm_gripette_simu/tests",
    "robots/openarm/openarm_gripette/tests",
    "robots/rebot/rebot_gripette/tests",
    "robots/rebot/rebot_gripette_model/tests",
    "robots/rebot/rebot_gripette_simu/tests",
]


def run_suite(suite: str) -> dict:
    env = dict(os.environ)
    # CPU budget: one thread per process; headless MuJoCo on the NVIDIA EGL
    # vendor (no test renders, but `import mujoco` may touch EGL).
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MUJOCO_GL="egl",
               __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / "junit.xml"
        subprocess.run(
            ["nice", "-n", "10", sys.executable, "-m", "pytest", "-q",
             "-p", "no:cacheprovider", f"--junitxml={xml_path}", suite],
            cwd=REPO, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        res = {"passed": [], "skipped": [], "failed": []}
        if not xml_path.exists():
            res["failed"].append("<no junit output>")
            return res
        for tc in ET.parse(xml_path).getroot().iter("testcase"):
            name = f"{tc.get('classname')}::{tc.get('name')}"
            if tc.find("skipped") is not None:
                res["skipped"].append(name)
            elif tc.find("failure") is not None or tc.find("error") is not None:
                res["failed"].append(name)
            else:
                res["passed"].append(name)
    return {k: sorted(v) for k, v in res.items()}


def main():
    out = Path(sys.argv[1])
    result = {}
    for suite in SUITES:
        if not (REPO / suite).exists():
            continue
        result[suite] = run_suite(suite)
        r = result[suite]
        print(f"{suite}: {len(r['passed'])} passed, {len(r['skipped'])} skipped, "
              f"{len(r['failed'])} failed")
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
