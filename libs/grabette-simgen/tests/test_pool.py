"""CPU caps of the heavy jobs (pool.py, Task 10d); ordered parallel episodes (runner.run_seeds)."""
import itertools
import os

import pytest

from grabette_simgen.pool import NICE, WORKERS_DEFAULT, single_thread_pool, worker_caps
from grabette_simgen.runner import run_seeds


def fake_episode(args):
    """Stand-in for runner.episode_job (module level: picklable for the spawn pool): every
    3rd seed fails; the result depends on the seed only."""
    import time
    task, embodiment, seed = args
    time.sleep(0.05 * (seed % 4))           # out-of-order completion in the pool
    return seed, f"record {seed}", seed % 3 != 1, {"pid": os.getpid()}


def _first_successes(workers: int, n: int, seed0: int = 0):
    """The generate loop's consumption: (seeds tried, seeds kept) for n successes."""
    tried, kept = [], []
    results = run_seeds(fake_episode, (("task", "floating", s) for s in range(seed0, seed0 + 3 * n)), workers)
    for seed, rec, ok, info in results:
        tried.append(seed)
        if ok:
            kept.append((seed, rec))
            if len(kept) >= n:
                results.close()
                break
    return tried, kept


def test_run_seeds_same_episodes_with_two_workers():
    """Same seeds tried, same episodes kept, same order with 1 and 2 workers (the parallel
    generate writes exactly the serial dataset); the 2-worker run used other processes."""
    assert _first_successes(1, 7) == _first_successes(2, 7) == _first_successes(2, 7)
    pids = {info["pid"] for _, _, _, info in itertools.islice(
        run_seeds(fake_episode, (("t", "e", s) for s in range(6)), 2), 6)}
    assert os.getpid() not in pids


def test_one_worker_runs_one_job_ahead():
    """workers = 1 (Task 11c): the next job runs in a background thread while the consumer
    holds the current result, never more than one ahead; same results in order; a job's
    exception reaches the consumer; closing stops the thread."""
    import threading
    import time
    started, threads = [], set()

    def job(a):
        started.append(a)
        threads.add(threading.get_ident())
        if a == 99:
            raise RuntimeError("job failed")
        return a * 10

    gen = run_seeds(job, iter(range(6)), 1)
    assert next(gen) == 0
    time.sleep(0.2)
    assert started == [0, 1]                      # job 1 ran ahead, job 2 did not start
    assert list(gen) == [10, 20, 30, 40, 50]
    assert threading.get_ident() not in threads
    gen = run_seeds(job, iter([1, 99, 3]), 1)
    assert next(gen) == 10
    try:
        next(gen)
        raise AssertionError("no exception")
    except RuntimeError as e:
        assert "job failed" in str(e)
    started.clear()
    n_threads = threading.active_count()
    gen = run_seeds(job, iter(range(100)), 1)
    next(gen)
    gen.close()
    assert len(started) <= 2 and threading.active_count() == n_threads


def test_one_worker_stops_when_the_consumer_fails(monkeypatch):
    """The consumer raising (the writer failing, Ctrl-C) while the thread runs the next job:
    the exception propagates, no further job starts, the thread is gone (joined after its
    running job); a job running past JOIN_TIMEOUT_S does not block the consumer."""
    import threading
    import time

    import grabette_simgen.runner as runner
    started = []

    def job(a):
        started.append(a)
        time.sleep(0.3)
        return a

    n_threads = threading.active_count()
    gen = run_seeds(job, iter(range(100)), 1)
    assert next(gen) == 0
    time.sleep(0.05)                              # job 1 now runs in the thread
    t0 = time.perf_counter()
    try:
        gen.throw(KeyboardInterrupt)
        raise AssertionError("no exception")
    except KeyboardInterrupt:
        pass
    assert time.perf_counter() - t0 < 1.0         # waited for job 1 only
    assert started == [0, 1] and threading.active_count() == n_threads
    # a job longer than the join timeout: the consumer returns after the timeout, the
    # daemon thread finishes its job and exits without starting another one
    monkeypatch.setattr(runner, "JOIN_TIMEOUT_S", 0.1)
    started.clear()

    def slow(a):
        started.append(a)
        time.sleep(1.0 if a == 1 else 0.0)
        return a

    gen = run_seeds(slow, iter(range(100)), 1)
    assert next(gen) == 0
    time.sleep(0.05)                              # job 1 has started
    t0 = time.perf_counter()
    gen.close()
    assert time.perf_counter() - t0 < 0.5
    deadline = time.time() + 3
    while threading.active_count() != n_threads and time.time() < deadline:
        time.sleep(0.05)
    assert started == [0, 1] and threading.active_count() == n_threads


@pytest.mark.needs_library
def test_generate_stops_producer_when_writer_fails(monkeypatch):
    """`simgen generate --workers 1` whose writer fails after the first episode (a full disk):
    the error reaches the CLI and the one-ahead thread is stopped right away (CPU only:
    run_episode and write_dataset are stand-ins)."""
    import threading
    import time
    from pathlib import Path
    from types import SimpleNamespace

    from click.testing import CliRunner

    import grabette_simgen.runner as runner
    import grabette_simgen.writer as writer
    from grabette_simgen.cli import main
    task = Path(runner.__file__).parent / "tasks" / "red_cube_green_tray"
    started = []

    def fake_run_episode(spec, emb, seed, **kw):
        started.append(seed)
        time.sleep(0.3)
        return SimpleNamespace(meta={}), True, {"randomization": {}, "reason": None}

    def failing_writer(records, *a, **k):
        next(iter(records))
        raise OSError("No space left on device")

    monkeypatch.setattr(runner, "run_episode", fake_run_episode)
    monkeypatch.setattr(writer, "write_dataset", failing_writer)
    n_threads = threading.active_count()
    res = CliRunner().invoke(main, ["generate", str(task), "-n", "5", "--workers", "1", "--out", "/nonexistent"])
    assert isinstance(res.exception, OSError), res.output
    # episode 1 may or may not have started when the writer failed; nothing after it
    assert started in ([0], [0, 1]) and threading.active_count() == n_threads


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
