# grabette-simgen

Generates MuJoCo training episodes of a Grabette task ("put the red cube in the green box") from the
real demos. Each episode is a scene and a hand motion taken from real demos, re-randomized (look,
lights, distractors, camera mount), simulated, and kept only if it succeeds. The output is the real
pipeline's clean-stage LeRobot format, so sim episodes go through the same converters as real ones
and can be co-trained with them.

Why things are the way they are: [docs/simgen/DECISIONS.md](../../docs/simgen/DECISIONS.md).
Who works on what and the rules: [docs/simgen/WORKSTREAMS.md](../../docs/simgen/WORKSTREAMS.md).

## Install

From the repository root:

```bash
uv sync --all-packages                 # the workspace, simgen included
simgen library fetch                   # CC0 tables and rooms, ~120 MB, sha256-checked
```

The commands below assume the workspace venv is active (`source .venv/bin/activate`); otherwise
prefix them with `uv run`. The library goes to `$SIMGEN_TEXTURE_LIBRARY` (default `~/grabette-work/simgen_texture_library`).
Every command that loads a task needs it, rendering or not. The meshes are Git LFS files: run
`git lfs pull` after cloning.

### Rendering

- **Linux (NVIDIA):** `export MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json`.
  Run one render-heavy job per GPU. Parallel EGL jobs falling back to a second GPU froze a laptop.
- **macOS:** `export MUJOCO_GL=cgl`, also for the tests (their default is `egl`). macOS has no
  GLSL 3.30, so the fisheye post-processing runs on the CPU. Expect ~15 s per episode on an M5
  (3.2 s on a Linux GPU). Harmless noise: numpy `RuntimeWarning: ... in matmul`, the `objc`
  duplicate `AVFFrameReceiver` lines, and the `libtorchcodec` traceback (lerobot falls back to PyAV).

## Generate data for a grounded task

The task folder already holds its grounding, style pool and looks, so no real data is needed.

```bash
T=libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray
simgen check $T                                         # scenes compile and settle
simgen solve $T -n 20 --seed0 1000                      # gate: >= 18/20 on seed blocks 1000 and 2000
simgen generate $T -n 500 --workers 4 --out ~/grabette-work/sim_data/pilot_vNN_raw
```

Failed episodes are discarded and counted by reason in `meta/simgen.json`. Then convert exactly like
the real data (resize, grasp projection, chunk-relative stats; needs `ffmpeg`):

```bash
D=~/grabette-work/sim_data/pilot_vNN
uv run python policies/DiffusionPolicy/resize_dataset_videos.py --repo_id local/pilot_vNN --root ${D}_raw --output_root ${D}_480
uv run python -m grabette_dataset_tools.grasp_projection_convert --src_root ${D}_480 --dst_root ${D}_graspproj --repo_id local/pilot_vNN_graspproj
cp -R ${D}_graspproj ${D}_graspproj_chunkrel
uv run python -c "import sys; from grabette_dataset_tools.chunk_relative_stats import write_relative_action_stats as w; print(w(sys.argv[1], chunk_size=50, stride=50))" ${D}_graspproj_chunkrel
```

Check after conversion: exactly one close per episode, and no rotation jumps spliced
(`n_rot_jumps_spliced: 0`). Datasets live outside the repository and are cited by version.

## Ground a task from real demos

Needs the clean dataset, the pre-cleaning dataset and the raw Hub repo of the recordings.

```bash
simgen ground CLEAN --raw-repo <user>/<raw-repo> --orig-root ORIG --task $T --out $T/grounding.json
simgen tray-shape $T CLEAN                              # container size from the wrist videos
simgen style-pool $T                                    # keep the demo styles that succeed in sim
simgen realism build $T                                 # looks: tablecloth, room, colours, vignette
simgen replay-real $T CLEAN                             # gate: >= 80 % of real demos replay in sim
```

`ground` fails below 80 % of episodes kept. Rerun `style-pool` after any change to `task.yaml`.

## Commands

| Command | What it does |
|---|---|
| `simgen check` | Schema, compile, 1 s settle without spawn contacts |
| `simgen solve` | Scripted solver on N scenes, success rate vs `--min-rate` |
| `simgen generate` | N successful episodes as a clean-stage LeRobot dataset |
| `simgen ground` | `grounding.json` from a clean dataset |
| `simgen tray-shape` | Container dimensions from the wrist videos |
| `simgen style-pool` | `style_pool.json`: the demo styles the solver may use |
| `simgen realism build` | Look assets from the demos (needs a GL context) |
| `simgen realism room` | Recompute only the room tone of existing looks |
| `simgen library fetch` | Download the CC0 texture library |
| `simgen replay-real` | Replay real demos in their own grounded scenes |
| `simgen track-lead` | Measure the finger actuator lag |

`simgen <command> --help` lists the options.

## Task folder

`tasks/<task>/` holds `task.yaml` (objects, placement, randomization, solver, success predicates;
edited by hand), and three generated artefacts: `grounding.json`, `style_pool.json` (never merged by
hand: rerun `simgen style-pool`) and `realism/` (looks, with sha256 provenance). To write a new task,
see the `simgen-author` skill (`.claude/skills/simgen-author/SKILL.md`).

## Tests

```bash
uv run --package grabette-simgen --extra test pytest libs/grabette-simgen/tests
```

The gates are never loosened to make a run pass; see DECISIONS.md section 4.
