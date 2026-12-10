#!/usr/bin/env bash
#
# ACT defaults for the shared prep pipeline (policies/run_pipeline.sh):
# 8D absolute poses plus chunk-relative stats, training images at 648x486.
# Arguments after these defaults override them.
exec "$(cd "$(dirname "$0")/.." && pwd)/run_pipeline.sh" \
  --actions chunk-relative --image-size 648x486 "$@"
