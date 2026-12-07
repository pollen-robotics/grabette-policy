"""`simgen` CLI; with a leading --search, the replayed dataset's recorded per-episode arm
placements are ignored, so every seed's placement is searched (S1 snapshot, run_evals.py)."""
import sys

if len(sys.argv) > 1 and sys.argv[1] == "--search":
    del sys.argv[1]
    from grabette_simgen import simeval_openarm
    simeval_openarm.recorded_placements = lambda root: {}

from grabette_simgen.cli import main

main()
