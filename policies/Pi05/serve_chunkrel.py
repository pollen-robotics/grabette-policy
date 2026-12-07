"""Serve a chunk-relative checkpoint with Ficelle.

Ficelle runs the checkpoint's full postprocessor, whose last grabette step turns
chunk-relative offsets back into absolute poses from a reference pose that only
the robot has. This launcher registers the grabette steps and drops that inverse
step, so the server replies with the raw offsets evaluate.py converts itself
(exactly what its local --checkpoint path does). All arguments go to Ficelle's
serve.py unchanged.

Run from a Ficelle checkout, in its environment, with grabette-chunkrel added:

  cd <ficelle>
  uv run --with-editable <grabette-policy>/libs/grabette-chunkrel \\
      python <grabette-policy>/policies/Pi05/serve_chunkrel.py \\
      --checkpoint <user>/<task>-chunkrel --dtype float32 --transport iroh
"""

import os
import sys

import grabette_chunkrel.chunk_relative_processor  # noqa: F401  (registers the steps)

sys.path.insert(0, os.getcwd())
try:
    import policy_host
    import serve
except ImportError as e:
    raise SystemExit(f"Run this from a Ficelle checkout, in its environment ({e}).") from e

_make = policy_host.make_pre_post_processors


def _make_without_inverse(*args, **kwargs):
    pre, post = _make(*args, **kwargs)
    post.steps = [st for st in post.steps if "AbsoluteFromChunkRelative" not in type(st).__name__]
    return pre, post


policy_host.make_pre_post_processors = _make_without_inverse

if __name__ == "__main__":
    serve.main()
