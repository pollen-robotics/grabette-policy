"""CPU caps of the heavy jobs (pool.py, Task 10d)."""
import os

from grabette_simgen.pool import NICE, WORKERS_DEFAULT, single_thread_pool, worker_caps


def test_workers_default_leaves_cores():
    assert 1 <= WORKERS_DEFAULT <= 4
    assert WORKERS_DEFAULT == 1 or (os.cpu_count() or 1) - WORKERS_DEFAULT >= 6


def test_pool_workers_single_thread_and_niced():
    """Every worker: 1 OpenCV thread, OMP_NUM_THREADS=1 (set before numpy loads), nice >= NICE;
    the parent's environment is restored afterwards."""
    before = os.environ.get("OMP_NUM_THREADS")
    with single_thread_pool(2) as pool:
        caps = pool.map(worker_caps, range(4), chunksize=1)
    assert all(c == (1, max(NICE, c[1]), "1") and c[1] >= NICE for c in caps), caps
    assert os.environ.get("OMP_NUM_THREADS") == before
