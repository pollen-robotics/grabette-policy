"""CPU caps for the heavy jobs (Task 10d): use the machine, leave the user room.

* WORKERS_DEFAULT: at most 4 workers, at least 6 cores left free.
* Every heavy process runs at niceness >= NICE (`limit_process`), so the user's
  interactive work takes priority.
* Workers run ONE compute thread each. Unbounded, each spawned worker started
  its own OpenMP / OpenBLAS / MKL and OpenCV thread pools sized to the machine
  (79 threads per worker measured): 4 workers loaded 16 cores at ~30. The BLAS /
  OpenMP libraries read their thread count when numpy is first imported, which
  in a spawned child happens while it unpickles its task, before any initializer
  runs; so THREAD_VARS are set in the parent's environment for the pool's
  lifetime (children, incl. replacements of a dead worker, inherit them; the
  parent's own libraries are already loaded), and the initializer caps OpenCV.
* The orchestrating parent / a serial (workers = 1) run: OpenCV capped too
  (`limit_process`, called by the CLI and the serial branches).
"""
import contextlib
import os
from multiprocessing import get_context

WORKERS_DEFAULT = min(4, max(1, (os.cpu_count() or 1) - 6))
NICE = 10
PARENT_CV2_THREADS = 2
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def limit_process(cv2_threads: int = PARENT_CV2_THREADS) -> None:
    """This process: niceness at least NICE (absolute, not cumulative), OpenCV threads
    at most `cv2_threads`."""
    import cv2
    cur = os.getpriority(os.PRIO_PROCESS, 0)
    if cur < NICE:
        os.setpriority(os.PRIO_PROCESS, 0, NICE)
    cv2.setNumThreads(min(cv2_threads, max(1, cv2.getNumThreads())))


def _init_worker() -> None:
    limit_process(1)


def worker_caps(_=None) -> tuple[int, int, str | None]:
    """(cv2 threads, niceness, OMP_NUM_THREADS) of the calling process (tests)."""
    import cv2
    return cv2.getNumThreads(), os.getpriority(os.PRIO_PROCESS, 0), os.environ.get("OMP_NUM_THREADS")


@contextlib.contextmanager
def single_thread_pool(workers: int):
    """Spawn Pool of `workers` processes, one compute thread each, niceness >= NICE;
    the parent is capped too (`limit_process`)."""
    limit_process()
    saved = {k: os.environ.get(k) for k in THREAD_VARS}
    os.environ.update({k: "1" for k in THREAD_VARS})
    try:
        with get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            yield pool
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
