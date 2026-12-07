# Task 14 report: pilot sim dataset (500 eps), conversion, sim-vs-real check

Status: DONE_WITH_CONCERNS. No package change, no commit. No Hub upload, no training, no robot.
Safety: MUJOCO_GL=egl and __EGL_VENDOR_LIBRARY_FILENAMES=10_nvidia.json checked before every heavy job; one heavy job at a time; no EGL errors, no OOM (RSS of the generator grew 4.5 -> ~5.5 GB over the first 30 min, free RAM stayed > 40 GB); GPU temp 49-55 C.

## 1. Real pipeline (found)
Real dataset SteveNguyen/put_red_cube_green_box_merged_graspproj_chunkrel: 217 eps, 39650 frames, 30 fps, 480x360 cam0, 191 MB total (read-only; full copy at sim_data/real_graspproj_chunkrel, meta at sim_data/real_meta).
Sources: policies/DiffusionPolicy/run_pipeline.sh (steps 5-7), libs/grabette-dataset-tools README, chunk_relative_stats.py.
Raw -> (clean, convert: cartesian absolute poses, N/A for sim writer which emits the clean schema) -> resize 480x360 -> grasp projection -> chunk-relative stats:
1. `uv run --project policies/DiffusionPolicy python policies/DiffusionPolicy/resize_dataset_videos.py --repo_id local/X --root RAW --output_root X_480`  (defaults 480x360, crf 20, -g 1)
2. `uv run --project libs/grabette-dataset-tools python -m grabette_dataset_tools.grasp_projection_convert --src_root X_480 --dst_root X_graspproj --overwrite --repo_id local/X_graspproj`  (no --rest_is_closed; the real flag is unknown, see concerns)
3. copy X_graspproj -> X_graspproj_chunkrel, then `write_relative_action_stats(root, chunk_size=50)` (grabette_dataset_tools.chunk_relative_stats; library function only, no CLI; I wrapped it in scratchpad/t14/chunkrel.py: copytree + that call). Real stats.json has action_relative_meta chunk_size 50, stride 50.
4. (pipeline step 6 equivalent) `check_dataset_videos.py --repo_id local/X_graspproj_chunkrel --dataset_root ...` (decode check, 500/500 episodes OK).
Note: the stored `action` is ABSOLUTE pose (x,y,z m + rotvec) + (strategy, closure); chunk-relative encoding is done in the training processor; the step only rewrites stats.

## 2. Throughput
- `--workers 2` is NOT implemented: cli.py raises UsageError for workers != 1 (and test_generate_rejects_workers asserts it). So the 2-worker probe could not be run; I did not implement parallelism (out of scope). Pilot ran with --workers 1.
- Probe, 20 eps, workers 1 (seed0 1000): 22 attempts, 20 ok, ~437 s wall = ~22 s/ep including process start and final encode; clean.
- Pilot steady state ~15.6 s/ep.

## 3. Generation (sim_data/pilot_v1_raw, seed0 0, floating, red_cube_green_tray)
500/500 successes in 520 attempts (96.2%); failures: table_penetration 16, not_lifted:cube 4. Wall 7816 s (130 min). Raw 1.7 GB (960x720).
Command: `uv run --project WT/libs/grabette-simgen simgen generate WT/libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray -n 500 --workers 1 --seed0 0 --repo-id local/pilot_v1_raw --out sim_data/pilot_v1_raw`

## 4. Conversion (all under sim_data/, never in place)
- pilot_v1_480 (resize): 9 video files, info.json 3x360x480; 1.8 GB (crf 20 all-intra is larger than the 960x720 crf30 source).
- pilot_v1_graspproj: 500 eps; exactly one close 492, multiple closes 8, no close 0, with open events 500, sign-flipped 8 (the same count as multi-close, not verified to be the same episodes), median frames labelled close 38%. Sidecar lim_prox 1.6319, lim_dist 1.7802 rad.
- pilot_v1_graspproj_chunkrel: chunks 3422, frames 171100 (stats pass), n_rot_jumps_spliced 132 (real: 1 in 905 chunks).
- Converters needed no change and did not fail.

## 5. Comparison (artefacts: /tmp/claude-1000/pilot_v1/compare.json, compare.png, wrist_side_by_side.png; script scratchpad/t14/compare.py)
Schema verdict: identical (feature names/dtypes/shapes/names, fps 30, v3.0, robot_type, camera key observation.images.cam0 3x360x480, video info) EXCEPT:
- task string: real "put the red cube in the green box" vs sim "Pick the red cube and place it in the green tray".
- The Hub real dataset has NO meta/grasp_projection.json sidecar and no README card, so calibration cannot be compared; sim sidecar: lim_prox 1.6319, lim_dist 1.7802.
- Real stats.json lacks observation.state stats and carries an extra jump_cap_deg in action_relative_meta; its episode_index max is 179 for 217 episodes (stale stats from before merge). Real was probably produced with a slightly different chunkrel/stats version; the current code is what I used.
- Feature order differs (observation.state position) only.

Distribution mismatches (largest first):
1. Open-gripper aperture: real action closure p1/p50 = 0.109/0.56 (never < 0.03) and strategy p50 0.15; sim closure p50 ~0 and strategy p50 ~0 (open fingers at exactly 0 rad). Real operators hold the fingers partly closed; sim never does. By-decile closure (real 0.59,0.47,0.65,0.92,1.0,0.98,0.73,0.42,0.36,0.34 vs sim 0,0,0.43,0.99,1.0,0.98,0.51,0.02,0,0).
2. Episode length / speed: sim 310 frames median (10.4 s) vs real 177 (5.9 s). Median hand linear speed 0.022 vs 0.138 m/s, angular 0.12 vs 0.61 rad/s: the sim hand sits still for a large part of each episode.
3. Closure step timing (first frame of longest run with action closure >= 0.9): sim 2.73 s (26% of the episode) vs real 1.5 s (25%): same relative phase. Real: hand moving at the step (mean speed 0.176 m/s before, 0.124 after; last rest 0.87 s before and next rest 0.6 s after, medians). Sim: hand at rest (0.004 m/s before, 0.0001 after; rest 1 frame before and at the step). This is the known, accepted mismatch. Real contact time is not in the dataset, so "next rest" is the proxy. Multiple closes: real 27/217 episodes, sim 0.
4. Pose ranges outside the real range (sim extreme vs real extreme): x -0.177 (real -0.058), y max 0.561 (0.431), ay min -2.56 (-1.75), az max 1.78 (0.88); p1-p99 ranges are comparable (e.g. x [-0.065,0.290] vs [-0.024,0.278]). Tails only, but they come from world-frame placement and are worth a look.
5. Rotation jumps: sim 18 steps > 8.33 deg in 5 of 500 episodes (max 52 deg per step; 132 spliced chunks) vs real 1 step in 1 of 217 (max 116 deg). Not diagnosed.
6. Strategy channel: p99 0.508 (sim) vs 0.535 (real), strategy at the step median 0.37 vs 0.40: similar once closed.
7. Observation closure vs action closure correlation: sim 0.92, real 0.70.
Visual: big gap (see wrist_side_by_side.png): sim has saturated randomized colours (magenta/green table, no room background, black outside the lens, rendered fisheye), real shows textured table and clutter. Sim video is ~3.6 MB/ep vs real ~0.9 MB/ep.

## 6. Concerns
- --workers 2 does not exist; the pilot ran serial. 500 eps = 2.2 h; a larger run wants a real parallel path.
- Real `--rest_is_closed` usage and calibration sidecar unknown (not on the Hub); sim used the default.
- Task string differs; for co-training the language must be reconciled (or the mismatch is intended).
- Item 1 (open aperture) and item 2 (slower, rest-heavy sim hand) are the mismatches most likely to matter for co-training.
- 8 sign-flipped / multi-close episodes in grasp projection; 5 episodes with rotation jumps (items 5).

## Rerun at scale
```
WT=/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen
P=/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy
D=/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data
printenv MUJOCO_GL; printenv __EGL_VENDOR_LIBRARY_FILENAMES     # must be egl / 10_nvidia.json
uv run --project $WT/libs/grabette-simgen simgen generate $WT/libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray -n N --workers 1 --seed0 0 --repo-id local/RUN_raw --out $D/RUN_raw
nice -n 10 uv run --project $P/policies/DiffusionPolicy python $P/policies/DiffusionPolicy/resize_dataset_videos.py --repo_id local/RUN_raw --root $D/RUN_raw --output_root $D/RUN_480
uv run --project $P/libs/grabette-dataset-tools python -m grabette_dataset_tools.grasp_projection_convert --src_root $D/RUN_480 --dst_root $D/RUN_graspproj --overwrite --repo_id local/RUN_graspproj
uv run --project $P/libs/grabette-dataset-tools --with-editable $P/libs/grabette-chunkrel python <scratchpad>/t14/chunkrel.py $D/RUN_graspproj $D/RUN_graspproj_chunkrel
uv run --project $P/policies/DiffusionPolicy python $P/policies/DiffusionPolicy/check_dataset_videos.py --repo_id local/RUN_graspproj_chunkrel --dataset_root $D/RUN_graspproj_chunkrel
uv run --project $P/libs/grabette-dataset-tools --with matplotlib python <scratchpad>/t14/compare.py $D/real_graspproj_chunkrel $D/RUN_graspproj_chunkrel OUTDIR
```
Scripts live in /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t14/ (chunkrel.py, compare.py).
