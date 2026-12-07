"""Run the tree's own run_evals.py with every package imported from the extracted TREE (parent and
all children via PYTHONPATH). Usage: python evals_in_tree.py TREE OUT run [run ...]"""
import os
import subprocess
import sys

R = os.path.abspath(sys.argv[1])
PKGS = [f"{R}/libs/grabette-simgen", f"{R}/robots/openarm/openarm_gripette_model", f"{R}/robots/openarm/openarm_gripette_simu",
        f"{R}/libs/gripette-core", f"{R}/libs/gripette-sim", f"{R}/robots/openarm/openarm_gripette"]
env = dict(os.environ, PYTHONPATH=":".join(PKGS))
check = subprocess.run([sys.executable, "-c", "import grabette_simgen, openarm_gripette_model, openarm_gripette_simu;"
                        "print(grabette_simgen.__file__, openarm_gripette_model.__file__, openarm_gripette_simu.__file__)"],
                       env=env, capture_output=True, text=True, cwd="/tmp")
print("imports from:", check.stdout.strip(), check.stderr[-300:])
assert check.stdout.count(R) == 3
sys.exit(subprocess.run([sys.executable, f"{R}/libs/grabette-simgen/scripts/model_update/run_evals.py", *sys.argv[2:]],
                        env=env, cwd="/tmp").returncode)
