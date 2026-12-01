# Task 11c fix round 1 review

## Finding Verdicts
- I1: ADDRESSED. cli.py:151-170 (diff) binds `records = successes()` and closes it in a `finally` around write_dataset. This covers OSError, Ctrl-C and the ValueError path. The close runs successes' own `finally: results.close()`, which reaches run_seeds. runner.py:198-201: `stop.set()`, `slot.release()` and `t.join(JOIN_TIMEOUT_S)` run on close and also on an exception thrown at the yield.
- workers > 1: run_seeds is unchanged (runner.py:215-223). Closing it raises GeneratorExit inside the `with single_thread_pool`, so the pool is still terminated. The generator chain is closed in the same way.

## New Breakage in the Fix Diff
None.

Race analysis of `_one_ahead`:
- Producer blocked in `slot.acquire()`: the `finally` release wakes it, it sees `stop` and returns.
- Producer mid-job: after the job it puts its result, loops, acquires the leftover permit, sees `stop` and returns.
- Producer between `acquire` and the `stop` check when `stop.set()` fires: it may start one extra job. That is bounded by JOIN_TIMEOUT_S, and the tests accept `[0, 1]`.
- Surplus semaphore permits are harmless.
- `t.join(timeout)` leaves a daemon thread that exits after its job. The timeout is the one behavioral change; it is acceptable and documented.

Tests are meaningful and not timing-flaky:
- Stage 1 of test_one_worker_stops_when_the_consumer_fails: `gen.throw` while job 1 runs. It asserts propagation, a < 1.0 s wait against a 0.3 s job, thread count back to baseline, and `started == [0, 1]`.
- Stage 2 (monkeypatched join timeout 0.1 s, 1.0 s job): the close returns in under 0.5 s, then it polls up to 3 s for the thread to exit.
- test_generate_stops_producer_when_writer_fails: the CLI path with stand-ins, and it tolerates `[0]` or `[0, 1]`.
- Minor: `started == [0, 1]` assumes the 50 ms sleep is enough for job 1 to start. Under heavy CPU load it could rarely flake. The asserts are otherwise tolerant.

## Out-of-Scope Observations
- On the workers > 1 path, `pool.apply_async(...).get()` has no timeout. A hung worker would block the consumer. This is pre-existing.

## Verdict
I1 ADDRESSED. No new breakage. Approve.
