"""Record which tests pass in every suite the S1 model update can touch.

S1 (#42): simgen on the new OpenArm / Grabette models. Run before (032dd50) and
after the update; the two JSON files are compared test by test.

Each suite runs in its own pytest process (1 thread, nice 10), at most
min(4, ncpu - 6) at once, in the workspace venv.

Usage:
    <repo>/.venv/bin/python libs/grabette-simgen/scripts/model_update/list_passing_tests.py OUT.json
"""

import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]

SUITES = [
    "libs/grabette-simgen/tests",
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
    suites = [s for s in SUITES if (REPO / s).exists()]
    workers = max(1, min(4, (os.cpu_count() or 8) - 6))
    with ThreadPoolExecutor(workers) as ex:
        results = dict(zip(suites, ex.map(run_suite, suites)))
    for suite, r in results.items():
        print(f"{suite}: {len(r['passed'])} passed, {len(r['skipped'])} skipped, "
              f"{len(r['failed'])} failed")
        for f in r["failed"]:
            print("   FAILED", f)
    out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
