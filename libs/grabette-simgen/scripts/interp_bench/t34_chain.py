"""Task 34: the four sharded ACT runs one after the other: no filter (exp alpha 1.0) and ff2, two replicates each.
Usage: python t34_chain.py TREE SD_OUT"""
import subprocess
import sys
from pathlib import Path

TREE, SD = sys.argv[1], Path(sys.argv[2])
HERE = Path(__file__).parent
for name, mode, alpha in (("none_r1", "exp", "1.0"), ("ff2_r1", "ff2", "0.3"), ("none_r2", "exp", "1.0"),
                          ("ff2_r2", "ff2", "0.3")):
    if (SD / name / "episodes").exists():
        continue
    r = subprocess.run([sys.executable, str(HERE / "sharded_eval.py"), TREE, str(SD / name), mode, alpha])
    print(name, "exit", r.returncode, flush=True)
