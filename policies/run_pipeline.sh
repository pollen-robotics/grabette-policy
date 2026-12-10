#!/usr/bin/env bash
#
# One data-prep pipeline for every Grabette policy.
#
#   raw dataset (8D absolute pose, with is_lost)
#     └─ clean_dataset.py            reject unrecoverable SLAM loss, keep the training camera(s)
#     └─ normalize_raw               observation.state, camera -> cam0, strip the arm prefix
#     └─ action representation       the only fork
#          ├─ deltas                 convert_dataset.py: 11D per-step camera-local deltas
#          │                         (Diffusion Policy, and π0.5 by default)
#          └─ chunk-relative         keep the 8D absolute poses and write chunk-relative
#                                    stats (ACT, and π0.5 with GRABETTE_CHUNK_RELATIVE=1)
#     └─ resize_dataset_videos.py    training copy at --image-size (per branch, after the
#                                    representation, so a full-res sibling is kept)
#     └─ grasp_projection_convert    optional, on the dataset that training reads
#     └─ check_dataset_videos.py     decode-check the training copy
#     └─ analyze_dataset.py          QA, optional
#
# Chunk-relative actions cannot be stored: the same frame is an offset from a
# different reference pose in every chunk that contains it, and a LeRobot
# dataset holds one action per frame. That branch leaves the absolute poses
# in the file. The ACT launcher inserts the processor step; π0.5 replaces
# LeRobot's elementwise one when GRABETTE_CHUNK_RELATIVE=1.
#
# Grasp projection runs AFTER the delta conversion. convert_dataset.py rewrites
# the gripper channel names back to proximal/distal and rebuilds
# observation.state from the action gripper, which would undo a projection
# done earlier. On the chunk-relative branch it runs BEFORE the stats pass,
# because the projection recomputes absolute stats and the stats pass would
# otherwise be overwritten.
#
# --image-size is the training resolution of this run, for every output.
# Diffusion's policy resizes 480x360 further to 236x236 internally. ACT has no
# internal resize, so its wrapper asks for the Gripette stream size, 648x486.
# One invocation cannot emit two resolutions; run it twice for that.
#
# The policy directories' run_pipeline.sh are wrappers that set the defaults
# those policies were trained with. This script is the implementation.
#
# Usage:
#   ./run_pipeline.sh <raw_repo_id> --actions deltas|chunk-relative|both [options]
#
# Options:
#   --actions MODE        deltas | chunk-relative | both   (required)
#   --raw-root DIR        local root of the raw dataset (omit if it's on the Hub)
#   --work DIR            scratch dir for intermediate datasets
#                         (default: ~/.cache/grabette_pipeline/<name> for deltas
#                         and both, <name>_act for chunk-relative — real disk, not /tmp)
#   --image-size WxH      training image size. Required unless --no-resize.
#                         Diffusion wrapper: 480x360. ACT wrapper: 648x486.
#   --no-resize           keep the dataset's image size
#   --camera NAME         camera stream to keep, renamed to cam0 when it isn't
#                         already (default: cam0). e.g. right_cam0
#   --cameras "C ..."     camera stream(s) to KEEP, or "all". Not together with
#                         --camera. A single non-cam0 name is renamed to cam0.
#   --strip-prefix P      channel-name prefix to drop (e.g. right_)
#   --task TEXT           replace every episode's task string (π0.5 is
#                         conditioned on this verbatim)
#   --proprioception M    deltas only: none (default) | relative
#   --smooth-poses N      deltas only: Savitzky-Golay window (odd, frames) on the
#                         absolute poses before differencing. Default: off.
#   --chunk-size K        chunk-relative only: stats horizon (default: 50).
#                         Must match the policy chunk_size.
#   --max-lost-run N      clean: reject if longest lost run > N (default: script's 10)
#   --grasp-projection    re-express the gripper channels as (strategy, closure)
#   --rest-is-closed      --grasp-projection: operator holds the gripper CLOSED when idle
#   --close-at F          --grasp-projection: fire the full close once the human
#                         closure has covered fraction F of its ramp (e.g. 0.8)
#   --close-stop-speed V  --grasp-projection: or once the hand slows below V m/s
#                         (e.g. 0.03), whichever comes first
#   --projection-repo-id ID
#                         repo_id the projected dataset is opened under for its
#                         stats pass. Defaults to a local id (no Hub access).
#                         Not valid with --actions both, which projects two datasets.
#   --no-qa               skip analyze_dataset.py
#   -h, --help            show this help
#
# Examples:
#   ./run_pipeline.sh <user>/raw --actions deltas --image-size 480x360 --grasp-projection
#   ./run_pipeline.sh <user>/raw --actions chunk-relative --image-size 648x486 \
#       --camera right_cam0 --strip-prefix right_
#   ./run_pipeline.sh <user>/raw --actions both --image-size 480x360 --grasp-projection

set -euo pipefail

usage() { awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; }

for arg in "$@"; do
  if [[ "$arg" == "-h" || "$arg" == "--help" ]]; then
    usage
    exit 0
  fi
done

RAW="" RAW_ROOT="" WORK="" ACTIONS="" CAMERA="" CAMERAS="" PREFIX="" TASK=""
PROPRIO="none" SMOOTH_POSES="" CHUNK=50 CHUNK_EXPLICIT=0 MAX_LOST_RUN=""
DO_PROJECTION=0 REST_IS_CLOSED=0 PROJ_REPO_ID="" CLOSE_AT="" CLOSE_STOP_SPEED=""
DO_QA=1 IMAGE_SIZE="" DO_RESIZE=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --actions)          ACTIONS="$2"; shift 2 ;;
    --raw-root)         RAW_ROOT="$2"; shift 2 ;;
    --work)             WORK="$2"; shift 2 ;;
    --image-size)       IMAGE_SIZE="$2"; shift 2 ;;
    --no-resize)        DO_RESIZE=0; shift ;;
    --camera)           CAMERA="$2"; CAMERAS=""; shift 2 ;;
    --cameras)          CAMERAS="$2"; CAMERA=""; shift 2 ;;
    --strip-prefix)     PREFIX="$2"; shift 2 ;;
    --task)             TASK="$2"; shift 2 ;;
    --proprioception)   PROPRIO="$2"; shift 2 ;;
    --smooth-poses)     SMOOTH_POSES="$2"; shift 2 ;;
    --chunk-size)       CHUNK="$2"; CHUNK_EXPLICIT=1; shift 2 ;;
    --max-lost-run)     MAX_LOST_RUN="$2"; shift 2 ;;
    --grasp-projection) DO_PROJECTION=1; shift ;;
    --rest-is-closed)   REST_IS_CLOSED=1; shift ;;
    --close-at)         CLOSE_AT="$2"; shift 2 ;;
    --close-stop-speed) CLOSE_STOP_SPEED="$2"; shift 2 ;;
    --projection-repo-id) PROJ_REPO_ID="$2"; shift 2 ;;
    --no-qa)            DO_QA=0; shift ;;
    -*)                 echo "Unknown option: $1" >&2; exit 1 ;;
    *)                  if [[ -z "$RAW" ]]; then RAW="$1"; shift; else echo "Unexpected arg: $1" >&2; exit 1; fi ;;
  esac
done

[[ -n "$RAW" ]] || { echo "ERROR: raw dataset repo_id is required." >&2; echo; usage; exit 1; }
case "$ACTIONS" in
  deltas|chunk-relative|both) ;;
  "") echo "ERROR: --actions deltas|chunk-relative|both is required." >&2; exit 1 ;;
  *)  echo "ERROR: --actions must be deltas, chunk-relative, or both (got '$ACTIONS')." >&2; exit 1 ;;
esac
if [[ "$DO_RESIZE" == 1 ]]; then
  [[ "$IMAGE_SIZE" =~ ^([0-9]+)x([0-9]+)$ ]] || {
    echo "ERROR: --image-size WxH is required (or pass --no-resize). Got '${IMAGE_SIZE:-nothing}'." >&2
    exit 1
  }
  IMG_W="${BASH_REMATCH[1]}" IMG_H="${BASH_REMATCH[2]}"
fi
if [[ "$ACTIONS" == "chunk-relative" && -n "$SMOOTH_POSES" ]]; then
  echo "ERROR: --smooth-poses applies to delta conversion only." >&2; exit 1
fi
if [[ "$ACTIONS" == "chunk-relative" && "$PROPRIO" != "none" ]]; then
  echo "ERROR: --proprioception $PROPRIO applies to delta conversion only." >&2; exit 1
fi
if [[ "$ACTIONS" == "deltas" && "$CHUNK_EXPLICIT" == 1 ]]; then
  echo "ERROR: --chunk-size applies to chunk-relative stats only." >&2; exit 1
fi
if [[ -n "$PROJ_REPO_ID" && "$ACTIONS" == "both" && "$DO_PROJECTION" == 1 ]]; then
  echo "ERROR: --projection-repo-id names one dataset; --actions both projects two. Omit it." >&2
  exit 1
fi
case "$PROPRIO" in
  none|relative) ;;
  *) echo "ERROR: --proprioception must be none or relative (got '$PROPRIO')." >&2; exit 1 ;;
esac

POLICIES=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$POLICIES/.." && pwd)
DIFFUSION="$POLICIES/DiffusionPolicy"
TOOLS="$REPO/libs/grabette-dataset-tools"

BASE="${RAW##*/}"
if [[ -z "$WORK" ]]; then
  SUFFIX=""
  [[ "$ACTIONS" == "chunk-relative" ]] && SUFFIX="_act"
  WORK="${XDG_CACHE_HOME:-$HOME/.cache}/grabette_pipeline/${BASE}${SUFFIX}"
fi
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
WORK_FSTYPE=$(df -PT "$WORK" 2>/dev/null | awk 'NR==2{print $2}' || true)
if [[ "$WORK_FSTYPE" == "tmpfs" || "$WORK_FSTYPE" == "ramfs" ]]; then
  echo "WARNING: work dir '$WORK' is on $WORK_FSTYPE (RAM-backed)." >&2
  echo "         Datasets there consume RAM, can be silently truncated (corrupt" >&2
  echo "         videos), and are lost on reboot. Pass --work <dir-on-disk>." >&2
fi

# Expanded as ${A[@]+"${A[@]}"}: bash 3.2 (macOS) treats an empty array as unset under set -u.
RAW_ROOT_ARG=(); [[ -n "$RAW_ROOT" ]] && RAW_ROOT_ARG=(--root "$RAW_ROOT")
CLEAN_EXTRA=();  [[ -n "$MAX_LOST_RUN" ]] && CLEAN_EXTRA=(--max_lost_run "$MAX_LOST_RUN")
if [[ -z "$CAMERA" && -z "$CAMERAS" ]]; then
  CAMERA="cam0"
fi
if [[ -n "$CAMERA" ]]; then
  CLEAN_EXTRA+=(--keep_cameras "$CAMERA")
elif [[ "$CAMERAS" != "all" ]]; then
  # shellcheck disable=SC2206
  CLEAN_EXTRA+=(--keep_cameras $CAMERAS)
fi

# Rename a single kept camera to cam0. Several cameras, or cam0 itself, stay as recorded.
RENAME_CAMERA=""
if [[ -n "$CAMERA" && "$CAMERA" != "cam0" ]]; then
  RENAME_CAMERA="$CAMERA"
elif [[ -n "$CAMERAS" && "$CAMERAS" != "all" ]]; then
  # shellcheck disable=SC2206
  _cams=($CAMERAS)
  if [[ ${#_cams[@]} -eq 1 && "${_cams[0]}" != "cam0" ]]; then
    RENAME_CAMERA="${_cams[0]}"
  fi
fi

WANT_DELTAS=0 WANT_CHUNK=0
[[ "$ACTIONS" == "deltas" || "$ACTIONS" == "both" ]] && WANT_DELTAS=1
[[ "$ACTIONS" == "chunk-relative" || "$ACTIONS" == "both" ]] && WANT_CHUNK=1

echo "════════════════════════════════════════════════════════════════"
echo "  Grabette data prep"
echo "    raw dataset : $RAW ${RAW_ROOT:+(root $RAW_ROOT)}"
echo "    work dir    : $WORK"
echo "    actions     : $ACTIONS"
echo "    camera      : ${CAMERA:-${CAMERAS}}   prefix: ${PREFIX:-none}"
echo "    image size  : $([[ "$DO_RESIZE" == 1 ]] && echo "$IMAGE_SIZE" || echo "unchanged")"
if [[ "$WANT_DELTAS" == 1 ]]; then
  echo "    deltas      : proprioception=$PROPRIO  smooth_poses=${SMOOTH_POSES:-off}"
fi
if [[ "$WANT_CHUNK" == 1 ]]; then
  echo "    chunk-rel   : chunk_size=$CHUNK"
fi
echo "    gripper     : $([[ "$DO_PROJECTION" == 1 ]] && echo "project to (strategy, closure)" || echo "raw joint angles")"
echo "════════════════════════════════════════════════════════════════"

CLEAN_ID="local/${BASE}_clean"
CLEAN_ROOT="$WORK/clean"
echo; echo "==> clean — reject episodes with unrecoverable SLAM loss"
uv run --project "$DIFFUSION" python "$DIFFUSION/clean_dataset.py" \
  --repo_id "$RAW" ${RAW_ROOT_ARG[@]+"${RAW_ROOT_ARG[@]}"} \
  --output_repo_id "$CLEAN_ID" --output_root "$CLEAN_ROOT" --overwrite_output \
  ${CLEAN_EXTRA[@]+"${CLEAN_EXTRA[@]}"}

NORM_ID="local/${BASE}_normalized"
NORM_ROOT="$WORK/normalized"
NORM_EXTRA=()
[[ -n "$RENAME_CAMERA" ]] && NORM_EXTRA+=(--camera "$RENAME_CAMERA")
[[ -n "$PREFIX" ]] && NORM_EXTRA+=(--strip_prefix "$PREFIX")
[[ -n "$TASK" ]] && NORM_EXTRA+=(--task "$TASK")
echo; echo "==> normalize — observation.state, camera -> cam0, unprefixed names"
uv run --project "$TOOLS" python -m grabette_dataset_tools.normalize_raw \
  --src_root "$CLEAN_ROOT" --dst_root "$NORM_ROOT" --repo_id "$NORM_ID" \
  ${NORM_EXTRA[@]+"${NORM_EXTRA[@]}"} --overwrite

run_video_check() {
  local id="$1" root="$2" what="$3"
  echo; echo "==> video integrity — decode-check $what"
  if ! uv run --project "$DIFFUSION" python "$DIFFUSION/check_dataset_videos.py" \
      --repo_id "$id" --dataset_root "$root"; then
    echo "ERROR: corrupt video segment(s) in $root — see above. Re-run the pipeline." >&2
    exit 1
  fi
}

resize_copy() {
  local src_id="$1" src_root="$2" dst_id="$3" dst_root="$4"
  echo; echo "==> resize — ${IMG_W}x${IMG_H} training copy"
  echo "    $src_root -> $dst_root"
  rm -rf "$dst_root"
  uv run --project "$DIFFUSION" python "$DIFFUSION/resize_dataset_videos.py" \
    --repo_id "$src_id" --root "$src_root" --output_root "$dst_root" \
    --width "$IMG_W" --height "$IMG_H"
  run_video_check "$dst_id" "$dst_root" "the ${IMG_W}x${IMG_H} copy"
}

project_gripper() {
  local src_root="$1" dst_id="$2" dst_root="$3"
  local extra=() repo_id
  [[ "$REST_IS_CLOSED" == 1 ]] && extra=(--rest_is_closed)
  [[ -n "$CLOSE_AT" ]] && extra+=(--close_at "$CLOSE_AT")
  [[ -n "$CLOSE_STOP_SPEED" ]] && extra+=(--close_stop_speed "$CLOSE_STOP_SPEED")
  repo_id="${PROJ_REPO_ID:-$dst_id}"
  echo; echo "==> grasp projection — gripper angles -> (strategy, closure)"
  echo "    $src_root -> $dst_root"
  if ! uv run --project "$TOOLS" python -m grabette_dataset_tools.grasp_projection_convert \
      --src_root "$src_root" --dst_root "$dst_root" --overwrite \
      --repo_id "$repo_id" ${extra[@]+"${extra[@]}"}; then
    echo "ERROR: the grasp projection step failed." >&2
    echo "       Stats are NOT optional here — closure is 0..1 where the raw angle" >&2
    echo "       was radians, so stale stats mis-normalise the channel." >&2
    exit 1
  fi
}

run_qa() {
  local id="$1" root="$2"
  if [[ "$DO_QA" == 1 ]]; then
    echo; echo "==> analyze — QA on $root"
    uv run --project "$DIFFUSION" python "$DIFFUSION/analyze_dataset.py" \
      --repo_id "$id" --root "$root"
  fi
}

# No resize means the normalized videos are what training decodes. A later
# branch only copies them. With --image-size, each branch re-encodes its own
# training copy and that copy is what gets checked.
if [[ "$DO_RESIZE" == 0 ]]; then
  run_video_check "$NORM_ID" "$NORM_ROOT" "the normalized dataset"
fi

DELTA_ID="" DELTA_ROOT="" CHUNK_ID="" CHUNK_ROOT=""

if [[ "$WANT_DELTAS" == 1 ]]; then
  DELTA_ID="local/${BASE}_deltas"
  DELTA_ROOT="$WORK/deltas"
  CONVERT_EXTRA=()
  [[ -n "$SMOOTH_POSES" ]] && CONVERT_EXTRA=(--smooth_poses "$SMOOTH_POSES")
  echo; echo "==> convert — camera-local deltas + per-frame despike (11D)"
  uv run --project "$DIFFUSION" python "$DIFFUSION/convert_dataset.py" \
    --repo_id "$NORM_ID" --root "$NORM_ROOT" \
    --proprioception "$PROPRIO" \
    --output_repo_id "$DELTA_ID" --output_root "$DELTA_ROOT" --overwrite_output \
    ${CONVERT_EXTRA[@]+"${CONVERT_EXTRA[@]}"}

  if [[ "$DO_RESIZE" == 1 ]]; then
    RESIZE_ID="local/${BASE}_deltas_${IMG_W}x${IMG_H}"
    RESIZE_ROOT="$WORK/deltas_${IMG_W}x${IMG_H}"
    resize_copy "$DELTA_ID" "$DELTA_ROOT" "$RESIZE_ID" "$RESIZE_ROOT"
    DELTA_ID="$RESIZE_ID"
    DELTA_ROOT="$RESIZE_ROOT"
  fi
  if [[ "$DO_PROJECTION" == 1 ]]; then
    PROJ_ID="local/${BASE}_deltas_graspproj"
    PROJ_ROOT="$WORK/deltas_graspproj"
    project_gripper "$DELTA_ROOT" "$PROJ_ID" "$PROJ_ROOT"
    DELTA_ID="$PROJ_ID"
    DELTA_ROOT="$PROJ_ROOT"
  fi
  run_qa "$DELTA_ID" "$DELTA_ROOT"
fi

if [[ "$WANT_CHUNK" == 1 ]]; then
  CHUNK_ID="$NORM_ID"
  CHUNK_ROOT="$NORM_ROOT"
  if [[ "$DO_RESIZE" == 1 ]]; then
    RESIZE_ID="local/${BASE}_chunkrel_${IMG_W}x${IMG_H}"
    RESIZE_ROOT="$WORK/chunkrel_${IMG_W}x${IMG_H}"
    resize_copy "$NORM_ID" "$NORM_ROOT" "$RESIZE_ID" "$RESIZE_ROOT"
    CHUNK_ID="$RESIZE_ID"
    CHUNK_ROOT="$RESIZE_ROOT"
  fi
  if [[ "$DO_PROJECTION" == 1 ]]; then
    PROJ_ID="local/${BASE}_chunkrel_graspproj"
    PROJ_ROOT="$WORK/chunkrel_graspproj"
    project_gripper "$CHUNK_ROOT" "$PROJ_ID" "$PROJ_ROOT"
    CHUNK_ID="$PROJ_ID"
    CHUNK_ROOT="$PROJ_ROOT"
  fi
  echo; echo "==> chunk-relative action stats (chunk_size=$CHUNK)"
  uv run --project "$TOOLS" python -c "
from pathlib import Path
from grabette_dataset_tools.chunk_relative_stats import write_relative_action_stats as w
print(w(Path('$CHUNK_ROOT'), chunk_size=$CHUNK))"
  run_qa "$CHUNK_ID" "$CHUNK_ROOT"
fi

image_size_of() {
  python3 -c "
import json
feats = json.load(open('$1/meta/info.json'))['features']
key = 'observation.images.cam0'
if key not in feats:
    key = next(k for k in feats if k.startswith('observation.images.'))
s = feats[key]['shape']
print(f'{s[2]}x{s[1]}')
"
}

gripper_line() {
  if [[ "$DO_PROJECTION" == 1 ]]; then
    echo "    gripper : (strategy, closure) — projected (evaluate.py --grasp_projection auto detects it)"
  else
    echo "    gripper : RAW JOINT ANGLES (radians) — not projected"
    echo "              a position servo replaying a demonstrated angle under-closes"
  fi
}

echo; echo "════════════════════════════════════════════════════════════════"
echo "  Data prep complete."
TRAIN_CMD_FILE="$WORK/train_command.txt"
{
  echo "# Generated by policies/run_pipeline.sh — train on the PREPARED dataset (not the raw repo id!)."
  echo "# actions: $ACTIONS    image: $([[ "$DO_RESIZE" == 1 ]] && echo "$IMAGE_SIZE" || echo unchanged)    grasp_projection: $DO_PROJECTION"
} > "$TRAIN_CMD_FILE"

if [[ "$WANT_DELTAS" == 1 ]]; then
  echo "  Deltas (Diffusion Policy, π0.5):"
  echo "    repo_id : $DELTA_ID"
  echo "    root    : $DELTA_ROOT"
  echo "    images  : $(image_size_of "$DELTA_ROOT")"
  gripper_line
  [[ "$DO_RESIZE" == 1 ]] && echo "    (full-res delta copy kept at: $WORK/deltas)"
  cat >> "$TRAIN_CMD_FILE" <<EOF

# --- deltas: Diffusion Policy (run from policies/DiffusionPolicy) ---
cd "$REPO/policies/DiffusionPolicy"
uv run python train.py \\
    --dataset_repo_id $DELTA_ID --dataset_root $DELTA_ROOT \\
    --output_dir outputs/${BASE}_diffusion \\
    --training_steps 50000 --batch_size 64 --bf16 \\
    --num_workers 4 --prefetch_factor 2 \\
    --color_jitter --state_noise_std 0.01 \\
    --eval_freq 500 --save_freq 5000
# π0.5 trains on this same dataset. See policies/Pi05/README.md.
# evaluate with: evaluate.py --checkpoint <ckpt> --pose_frame P
EOF
fi

if [[ "$WANT_CHUNK" == 1 ]]; then
  FPS=$(python3 -c "import json; print(json.load(open('$CHUNK_ROOT/meta/info.json'))['fps'])")
  echo "  Chunk-relative (ACT):"
  echo "    repo_id : $CHUNK_ID"
  echo "    root    : $CHUNK_ROOT"
  echo "    fps     : $FPS (evaluate with --fps $FPS)"
  echo "    images  : $(image_size_of "$CHUNK_ROOT")"
  gripper_line
  cat >> "$TRAIN_CMD_FILE" <<EOF

# --- chunk-relative: ACT (run from policies/ACT) ---
cd "$REPO/policies/ACT"
uv run python train.py --policy.type=act \\
    --policy.chunk_size=$CHUNK --policy.n_action_steps=$CHUNK \\
    --policy.device=cuda --policy.push_to_hub=false \\
    --dataset.repo_id=$CHUNK_ID --dataset.root=$CHUNK_ROOT \\
    --batch_size=16 --num_workers=12 --steps=80000 --save_freq=10000 --log_freq=50 \\
    --output_dir=\$PWD/outputs/${BASE}_act --job_name=${BASE}_act
# evaluate with: evaluate.py --checkpoint <ckpt>/pretrained_model --chunk_relative auto --fps $FPS --pose_frame P
EOF
fi

echo
echo "  Train with (also saved to $TRAIN_CMD_FILE):"
sed 's/^/    /' "$TRAIN_CMD_FILE"
echo "════════════════════════════════════════════════════════════════"
