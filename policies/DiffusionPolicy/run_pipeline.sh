#!/usr/bin/env bash
#
# Diffusion Policy defaults for the shared prep pipeline (policies/run_pipeline.sh):
# 11D per-step camera-local deltas, training images at 480x360.
# Arguments after these defaults override them.
exec "$(cd "$(dirname "$0")/.." && pwd)/run_pipeline.sh" \
  --actions deltas --image-size 480x360 "$@"
