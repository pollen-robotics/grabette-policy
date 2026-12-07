# Task 11c report: faster wrist render and video encoding

Status: DONE_WITH_CONCERNS (1 worker is 2.2x faster, which meets the target. 2 workers are only 1.16x faster, because the
single LeRobot writer in the parent process limits them; see Concerns).
Worktree `.claude/worktrees/simgen`, branch feat/simgen, base ce448d0. Commits (not pushed):
- 6bfccc0 chore(simgen): look mix green_box 0.6 / blue_box 0.1 / library 0.3 (user ruling 2026-11-30). It also regenerates the style pool for the new spec hash.
- 9bab19b perf(simgen): fisheye faces at half density, remap / blur / gain on the GPU
- c3bd862 perf(simgen): generate --workers 1 runs the next episode while the writer encodes

Safety: before every heavy job I checked that `MUJOCO_GL=egl` and that `__EGL_VENDOR_LIBRARY_FILENAMES` named
`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`. I ran one heavy job at a time, with at most 4 workers, 1 thread each,
nice 10. There was no EGL error, no freeze and no OOM. Generate runs had 0 error lines, and GPU memory was 59 MiB
before and after each run.

Load: I timed only when the 1-minute load was below 1.5 (`until` loop on /proc/loadavg) and while vmstat showed
98-99 % idle CPU. Higher load-average values right after a run are the lag of my own previous job. Firefox and
chromium were the only other processes, at about 1-5 % CPU.

## Machine
- GPU: NVIDIA GeForce RTX 4070 Laptop, 8 GB, driver 620.70.06.
- Hardware encoders that PyAV 15.1 (libavcodec 61) can open: h264_nvenc, hevc_nvenc, av1_nvenc, and V4L2 m2m
  wrappers (h264 / hevc / mpeg4 / vp8_v4l2m2m; there is no such device here).
- The system ffmpeg also lists qsv / vaapi / amf / vulkan encoders.

## 1. Measured first (before any change; `scratchpad/t11c/timing.py`)
Method: seeds 0-4, one process (the parent caps: cv2 2 threads, nice 10), medians over the 5 episodes.
- Per frame: I timed the functions fisheye.py calls.
- Writer: I timed the LeRobot calls and the encoder-thread wall time.

| per frame (ms) | before (18:17, load 2.3) | before, repeat (18:53, load 2.6) |
|---|---|---|
| mjv_updateScene | 0.009 | 0.013 |
| draw (5 x mjr_render, CPU submit) | 0.69 | 0.79 |
| readback (mjr_readPixels incl. GPU wait, 1608x1068 atlas) | 2.49 | 2.53 |
| cv2.remap 960x720 | 2.29 | 2.59 |
| GaussianBlur sigma 1.1 | 0.88 | 0.94 |
| gain (cv2.multiply, float) | 1.25 | 1.47 |
| **wrist render total** | **7.71** | **8.29** |

| per episode (s, ~295 frames) | before | before, repeat |
|---|---|---|
| scene build / sim setup / renderer init | 0.19 / 0.34 / 0.16 | 0.19 / 0.40 / 0.18 |
| plan | 0.19 | 0.26 |
| physics | 0.37 | 0.38 |
| checks (penetration, tracking, success) | 0.30 | 0.35 |
| wrist render | 2.56 | 2.66 |
| run_episode total | 4.08 | 4.45 |
| writer: add_frame / save_episode (waits for the encoder) | 0.11 / 1.92 | 0.12 / 2.09 |
| writer: encoder thread wall | 2.02 | 2.18 |
| create + finalize (per dataset) | 0.11 | 0.12 |

Encoder thread, broken down (`bench_encode.py`, 300 real 960x720 sim frames):

| part (ms/frame) | time |
|---|---|
| PIL `Image.fromarray` + `VideoFrame.from_image` | 2.53 |
| LeRobot running stats (RunningQuantileStats on a 1/6 subsample) | 2.22 |
| libx264 g=2 crf=30, auto threads (11 in the parent) | 3.17 |
| libx264, 2 threads | 6.76 |
| libx264, 1 thread | 8.37 |
| libx264 at 480x360 | 1.03 |

So about 60 % of the encode time is LeRobot's own per-frame overhead, which is not the codec.

Where the GPU time goes (`probe_gpu.py`):
- Each mjr_render redraws the 4096² shadow map. With shadows off, draw + GPU time falls from 0.65 + 1.54 to 0.23 + 0.44 ms.
- Shadows are part of the look, so they are kept.

## 2. Render

### Face density: the sampling argument
- The dataset that trains is the 960x720 render downscaled 2x by the Task 14 resize (lanczos, 480x360). No content above
  the 480x360 Nyquist frequency survives.
- `FACE_DENSITY` is therefore 0.5 face px per 960x720 px, which is 1 face px per final px at the image centre.
- Off-axis the cube faces are pinholes, so they are denser. Measured face px per output px (`layout_info.py`), median /
  smallest direction: 0.51 / 0.50 at 0-10 deg, 0.73 / 0.61 at 30-40 deg, 0.79 / 0.58 at 60-70 deg, 0.63 / 0.55 at
  80-90 deg, 0.56 / 0.54 at 90-100 deg.
- The atlas shrinks from 1608x1068 (1.72 MP) to 811x538 (0.44 MP). The side strips (Task 11a) are kept.

### Blur compensation
- Coarser faces smooth the image more through the bilinear remap. The triangle kernel adds a variance of 1/6 face px²,
  i.e. 0.5 px² extra at density 0.5.
- `fisheye.lens_blur_sigma` takes that out of `LENS_BLUR_PX`: 1.1 becomes 0.843 px.
- Sweep (`bench_render.py`, 140 states of seeds 0-6, sharpness of the final frames vs the old render):

| sigma at density 0.5 | sharpness ratio |
|---|---|
| 0.80 | 1.07 |
| **0.843 (adopted)** | **1.03** |
| 0.90 | 0.99 |
| 0.68 (a model with bilinear + pixel box, 1/4) | 1.19 |

### Post-processing on the GPU
- Remap, blur and gain had become the main cost. They now run as three GL passes in the renderer's own EGL context,
  through PyOpenGL, which is already a mujoco dependency:
  1. blit MuJoCo's MSAA offscreen buffer into an atlas texture;
  2. remap pass, bilinear with pixel centres as cv2 uses them, rounded to 8 bit;
  3. horizontal Gaussian with cv2's 8-bit kernel and its BORDER_REFLECT_101 border;
  4. vertical Gaussian, rounded, x gain, rounded.
- Only the 960x720 RGB image is read back. MuJoCo's GL state is restored after the passes (program, VAO, texture
  units, glPush/PopAttrib, mjr_setBuffer).
- I tried fixed-point cv2 maps first: about 5 % gain, dropped.
- A faster CPU gain (tone LUT + vignette-only multiply) was slower: 2.6 ms vs 0.8 ms isolated. Dropped.

GPU vs the CPU chain on the same atlas (`check_gpu_post.py`, 20 states each):

| look | mean abs diff (levels) | max | share of px differing |
|---|---|---|---|
| green s1 | 0.033 | 2 | 3.3 % |
| blue s3 | 0.025 | 3 | — |
| library | 0.035 | 2 | — |

The cause is the bilinear weights: 8-bit on the GPU, 5-bit in cv2.

### After (per frame)
Wrist render, same seeds, `timing_after.json`:
- **3.11 ms/frame** (load 1.3), vs 8.29 in the paired before run: 2.7x. Of that, draw is 0.87; GPU wait + post + readback is 2.24.
- An earlier after-run measured 2.64 ms/frame. Machine variance between runs is about ±10 %.

Isolated bench, 140 states:

| variant | ms/frame |
|---|---|
| old | 7.7 |
| GPU post at density 1 | 2.84 |
| GPU post at density 0.5 (adopted) | 2.36 |

### Image equivalence (`bench_render_gpu.json`)
Method:
- Same 140 states, each variant through the exact Task 14 chain: LeRobot's libx264 g=2 crf=30 at 960x720, then
  resize_dataset_videos.py's ffmpeg command (lanczos 480x360, crf 20, g 1).
- Each variant is compared with the old render.
- Before any codec (2x INTER_AREA) / after the chain.

| variant | pre-codec MAD | final MAD | final p99 | sharpness ratio | colour diff (levels) |
|---|---|---|---|---|---|
| old, repeated | 0 | 0.04 | 1 | 1.00 | 0.00 |
| old with sigma 1.0 / 1.2 (a near-invisible change) | 0.13 | 2.21 / 2.18 | 12 | 1.11 / 0.91 | ≤ 0.01 |
| GPU post, density 1 | 0.02 | 2.05 | 12 | 0.99 | ≤ 0.01 |
| **adopted: GPU post, density 0.5, sigma 0.843** | **0.40** | **2.32** | **13** | **1.03** | **-0.02 .. -0.05** |
| density 0.75, sigma 1.04 | 0.19 | 2.22 | 12 | 1.01 | ≤ 0.03 |

- Any input change, however small, gets a final MAD of about 2.0-2.2 levels. This is the codec re-quantization floor.
- The adopted render is at that floor: +0.1-0.3 levels, p99 +1. Colour is unchanged (< 0.05 level) and sharpness is within 3 %.
- Density 0.75 is closer (pre-codec 0.19) but 0.47 ms/frame slower. Density 0.5 follows from the sampling argument, so I kept it.

## 3. Encode

### (a) Generating directly at 480x360: rejected (changes the images measurably)
- Render at 480x360 (density 1 there), encode crf 30 at 480x360, then run the same resize step at 480x360.

| variant | final MAD vs old | p99 | sharpness ratio | colour diff (levels) |
|---|---|---|---|---|
| direct 480x360, sigma 0.55 | 3.14 | 18 | 0.86 | R +0.10..+0.14, G -0.02..-0.07, B +0.07..+0.19 |
| direct 480x360, sigma 0.45 | 3.15 | 18 | 1.13 | — |
| direct 480x360, sigma 0.35 | 3.19 | 18 | 1.51 | — |
| codec floor | 2.0-2.2 | 12 | — | — |
| adopted path | 2.32 | 13 | — | — |

- Pre-codec MAD is 0.50-0.90. One crf-30 encode at 480x360 is a different compression than the real pipeline's 960x720
  encode followed by a downscale; its chroma is subsampled at 240x180.
- No sigma matches both sharpness and MAD, and it would also leave the raw sim dataset at 480x360 instead of the real
  clean data's 960x720.
- Not adopted. It needs a ruling if wanted.
- Expected gain if adopted: render about 1.97 vs 2.36 ms; encode x264 1.0 vs 3.2 ms and PIL about 0.6 vs 2.5 ms per frame.
  LeRobot's stats stay at 2.2 ms per frame.

### (b) Hardware encoder (h264_nvenc): rejected (format differs, small gain)
- LeRobot maps crf to constqp `qp`. With g=2, NVENC needs `bf=0`; otherwise it fails with "Gop Length should be greater
  than number of B frames + 1".

| | libx264 (current) | h264_nvenc |
|---|---|---|
| `video.extra_options` in info.json | {} (same as the real data) | {"bf": 0}; the resize step would carry it into the final data |
| profile | High (same as the real data) | Main |
| `has_b_frames` | True | False |
| encode ms/frame | 3.27 | 2.40 at qp 30, 1.68 at qp 26 |
| file size | — | 1.8-2.3x larger |
| final MAD vs libx264 | — | 1.9 (codec floor) |
| decode check | — | clean |

It saves at most about 1.6 ms of the encoder thread's 7.9 ms/frame and breaks the identical-format rule.

### Adopted instead: overlap
- `run_seeds(workers=1)` computes one episode ahead in a background thread, so episode k+1 renders and simulates while
  the LeRobot encoder writes episode k.
- Same results, same order. At most two records exist at once.
- A job's exception is raised in the consumer. Closing the generator stops the thread.
- The dataset is unchanged: codec, settings and the writer are untouched.

## 4. Result

### `simgen generate -n 20 --seed0 0`, CLI wall time incl. start-up (`run_gen.py`)
"Before" is the ce448d0 package export, imported through PYTHONPATH (the workers inherit it).

| | before | after | speed-up |
|---|---|---|---|
| 1 worker | 151.9 s = **7.60 s/episode** (load 0.5) | 69.2 s = **3.46 s/episode** (load 1.5) | **2.20x** |
| 2 workers | 73.2 s = **3.66 s/episode** (CPU idle; load avg 6.2 was the lag of the previous run) | 63.1 s = **3.15 s/episode** (load 1.4) | **1.16x** |

- All four runs: 20/20 successes in 20 attempts, 0 error lines.
- The before runs used the old look mix; the after runs use the ruling's mix. Seeds 0-9 draw the same sources under
  both mixes (see the eye check), and the per-frame render cost differs by less than 15 % across sources.

### Breakdown after (per episode, seeds 0-4, `timing_after.json`, load 1.3)

| stage (s/episode) | after |
|---|---|
| scene build / sim setup / renderer init | 0.24 / 0.45 / 0.18 |
| plan | 0.23 |
| physics | 0.41 |
| checks | 0.40 |
| wrist render | **1.10** (3.11 ms/frame; before 2.56-2.66) |
| run_episode | **3.21** (before 4.08-4.45) |
| writer, serial in this measurement (encoder thread) | 2.30 (unchanged) |

With 1 worker, generate now overlaps the writer with the next run_episode.

### Why 2 workers miss the 2x target
- All encoding happens in the parent: LeRobot has one serial writer, at about 2.1-2.3 s/episode. That is PIL 0.75,
  stats 0.65 and x264 0.95.
- The parent also unpickles every record (about 600 MB of frames per episode) from the workers.
- So the parent caps 2 workers near 3 s/episode, whatever the render costs. 1 worker is now as fast as 2.
- Options, none done:
  - per-worker shard datasets, then LeRobot aggregation (remux, no re-encode), so encodes run in parallel. But the
    workers would then encode with 1 thread each (x264 8.4 ms/frame) under the CPU caps, so the gain is unclear;
  - LeRobot's encoder-thread overhead (PIL + stats, 4.7 ms/frame) is outside simgen;
  - option (a) above, which needs a ruling.

## 5. Eye check pilot_v8 (seed0 0, 10 episodes, 2 workers)
- Generate: 10/10 in 10 attempts, 39.9 s = 3.99 s/episode (load 1.5; pilot_v7 took 40.4 s). With 10 episodes, start-up
  and the parent writer dominate.
- Conversion:
  - resize: OK;
  - graspproj: **exactly one close 10/10**, median labelled close 44 %;
  - chunkrel: 62 chunks, 3100 frames, 0 jumps and 0 rotation jumps spliced;
  - `check_dataset_videos.py`: all segments decode cleanly.
- Format: raw info.json and stream are identical to pilot_v7 and the real clean data (h264 High yuv420p 960x720, 30 fps,
  g 2, crf 30, extra_options {}, tb 1/15360). The final dataset is identical to v7 (480x360).
- Same frame count as v7: 2947.
- Re-simulation success 10/10. Lengths 8.0-12.5 s, max rotation step 2.8-4.6 deg/frame.

**Look sources of pilot_v8** (ruling mix 0.6 / 0.1 / 0.3), unchanged from v7 for these seeds:

| episode | source |
|---|---|
| ep0 | blue_box s3 |
| ep1 | green s1 |
| ep2 | library wood_table_001 / hospital_room |
| ep3 | green s1 |
| ep4 | library lacquered_cherry_wood / white_home_studio |
| ep5 | green s1 |
| ep6 | blue_box s3 |
| ep7-9 | green s1 |

Totals: green 6, blue 2, library 2.

**Colour per source** (final frames; sim every 5th frame; real every 30th):

| source | v8 mean RGB | v7 mean RGB | vs real |
|---|---|---|---|
| green_box | 120.4 / 123.4 / 121.2 | 120.4 / 123.5 / 121.3 | -0.7 / -2.2 / +0.4 |
| blue_box | 130.5 / 133.4 / 129.1 | 130.5 / 133.5 / 129.1 | -4.2 / -5.9 / -9.2 |
| library | 115.7 / 80.9 / 67.9 | 115.7 / 81.0 / 68.0 | — |

Every source is within 0.1 level of v7.

**Sharpness** (variance of the Laplacian, p50; real p10-p90: green 68.8-132.7, blue 56.3-193.5):

| source | v8 | v7 | real p50 |
|---|---|---|---|
| green_box | 101.6 | 97.4 | 106.3 |
| blue_box | 80.4 | 77.6 | 109.9 |
| library | 73.9 | 79.6 | — |

All three are inside the real band.

**v8 vs v7, same frames** (all 10 episodes have the same look and the same motion; `diff_vs_v7.json`):

| measure | value |
|---|---|
| MAD per episode | 1.71-2.77 (mean 2.26), the codec floor |
| p99 | 10-15 |
| colour | -0.03 / -0.03 / -0.04 |
| sharpness ratio | 1.02 |

`before_after.png` shows v7 | v8 | |diff| x8 for 4 episodes. The differences are codec noise at edges and in texture;
nothing is visible.

## Tests
- New in `test_fisheye`:
  - `test_gpu_post_matches_cpu_chain`: detailed shadowed checker scene; GPU vs cv2 chain on the read-back atlas, max ≤ 2,
    mean < 0.1, share > 1 level < 0.1 %;
  - `test_cheaper_render_matches_previous`: density 0.5 + lens_blur_sigma vs density 1 + 1.1 on the same scene,
    2x INTER_AREA; mean abs diff < 1 level, Laplacian sharpness within 10 %.
- The projection test is unchanged and passes (≤ 0.5 px, now at density 0.5 with the GPU post).
- New in `test_pool`: `test_one_worker_runs_one_job_ahead` (thread, never more than one ahead, order, exception, close).
- The writer is unchanged, so there is no new writer test.
- Pool, rerun because the spec changed (look mix): **156/163** (low distal 31/34; the style_pool.json diff is only the spec hash).
- Solve, rerun:

| seeds | result |
|---|---|
| seed0 1000 | **18/20** (1002, 1017 table_penetration, as before) |
| seed0 2000 | **20/20** |

- Full suite once at the end, sequential: **240 passed, 2 xfailed** (19.6 min).
- Ruff clean.

## Artefacts
- Datasets: `/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v8_eye10_raw` (+ `_480`, `_graspproj`,
  `_graspproj_chunkrel`), and `pilot_v8_eye10_raw_gen.json`.
- `/tmp/claude-1000/pilot_v8_eye10/`:
  - `ep00-09` mp4s, `contact_sheet.png`;
  - `before_after.png` (v7 | v8 | diff x8);
  - `diff_vs_v7.json`, `sharpness.json`, `stats.csv`;
  - `stats.json`: colour and sharpness per source, the v7 diff, s/episode, and all timing JSONs.
- Timing runs: `/tmp/claude-1000/t11c_runs/{before,after}_w{1,2}_gen.json` (+ datasets).
- Scripts and JSONs in `/tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11c/`:
  - timing.py, bench_encode.py, bench_render.py, bench_nvenc.py, probe_gpu.py, layout_info.py, bench_post.py,
    check_gpu_post.py, run_gen.py, eye11c.py, sharpness.py, diff_v7.py, merge_stats.py;
  - JSONs: timing_before / before2 / after, bench_encode, bench_render_t2 (first CPU variants), bench_render_gpu, bench_nvenc.

## Concerns
1. **2 workers: 1.16x, short of the 2x target.** The parent's single LeRobot writer (encode about 2.1-2.3 s/episode, of
   which about 60 % is LeRobot's PIL conversion and running stats) and the record transfer bound it. 1 worker (3.46
   s/episode) is now about as fast as 2 workers (3.15). Options are listed in section 4; none was done.
2. Option (a) (generate at 480x360) was not adopted: it changes the final images beyond the codec floor (MAD 3.1 vs
   2.0-2.3, p99 18 vs 12-13, colour shifts up to 0.2 level, sharpness off by -14 % / +13 % depending on sigma). It
   needs a ruling if the speed matters more.
3. The renderer now depends on PyOpenGL (already installed with mujoco) and on GLSL 330 in MuJoCo's EGL context. If
   MuJoCo is ever run on another GL backend, the shaders would need checking there.
4. Timing varies about ±10 % between runs on this laptop at the same load (render 2.64 vs 3.11 ms/frame in two after
   runs). Before and after were measured back-to-back on the same seeds.
5. The look-mix change did not change any of seeds 0-9's sources, so pilot_v8 has the same looks as v7. The lower
   blue share shows up only over more seeds.

## Fix round 1 (review task-11c-review.md, I1)

Commit fd1d91d: fix(simgen): generate stops the episode producer when the writer fails (not pushed).

**What was wrong.** If `write_dataset` raised (a LeRobot error, a full disk, Ctrl-C during save_episode), nothing closed
`successes()`. The `--workers 1` one-ahead thread then went on rendering the next episode, with a live EGL context,
until garbage collection.

**Fix.**
- `cli.generate` now does `records = successes(); try: write_dataset(records, ...) ... finally: records.close()`.
  This closes the pool for workers > 1 and the thread for workers = 1.
- `runner._one_ahead` on close or throw:
  - sets `stop` and releases the slot, so no new job starts;
  - joins the thread for at most `JOIN_TIMEOUT_S` = 60 s, which only bounds a hung job (an episode takes about 2-12 s);
  - a running job cannot be interrupted (it holds GL state). After the timeout the daemon thread finishes that job and
    exits without starting another.

**Tests (test_pool.py, CPU only):**
- `test_one_worker_stops_when_the_consumer_fails`:
  - KeyboardInterrupt thrown into `run_seeds(..., 1)` while job 1 runs: it propagates within 1 s, only jobs 0 and 1 ran,
    and the thread count is back to baseline;
  - with JOIN_TIMEOUT_S patched to 0.1 s and a 1 s job, `close()` returns in under 0.5 s, the thread then exits, and no
    job 2 starts.
- `test_generate_stops_producer_when_writer_fails`:
  - `simgen generate --workers 1 -n 5` through CliRunner, with stand-in `run_episode` and `write_dataset` (the writer
    raises OSError after the first record);
  - the OSError reaches the CLI, only episodes 0 (and possibly 1) ran, and the thread count is back to baseline;
  - checked against the bug: with `records.close()` disabled the test fails (2 threads alive instead of 1), and with it
    the test passes.

**Command and output:**
`uv run --project .claude/worktrees/simgen/libs/grabette-simgen pytest -q -p no:cacheprovider tests/test_pool.py`
-> `6 passed, 1 warning in 8.52s`, then 3 more runs: 6 passed each time (8.7-8.9 s). Ruff clean on cli.py, runner.py
and test_pool.py.
No full suite, solve or eye check was run (not needed per the fix brief); the writer and the render are unchanged.
