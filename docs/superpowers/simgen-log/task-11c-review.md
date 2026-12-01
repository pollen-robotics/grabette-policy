# Task 11c review (ce448d0..c3bd862)

Scope: brief, implementer report, code diff (fisheye.py, realism.py, runner.py, task.yaml, test_fisheye.py,
test_pool.py), plus context reads of cli.py `generate`, writer.py `write_dataset`, floating.py `make_sim`,
mujoco/egl `GLContext` and PyOpenGL `compileProgram`. Ran (no GPU):
`pytest tests/test_pool.py -k "one_worker or two_workers"` -> 2 passed. No GPU tests, solve or full suite run.

## Spec verdict

| # | Requirement | Verdict | Notes |
|---|---|---|---|
| 1 | Measure first | ✅ | Per-frame (update / draw / readback / remap / blur / gain) and per-episode (setup, plan, physics, checks, render, writer) medians over 5 seeds, two repeats; GPU and encoders listed; encoder thread split (PIL / stats / x264). |
| 2 | Cheaper render, same final images | ✅ | Density 0.5 with a stated Nyquist argument (and measured off-axis densities); side strips kept from 11a; one 960x720 readback instead of the 1.7 MP atlas; remap / blur / gain on GPU. Projection test unchanged; sharpness ratio 1.03, colour < 0.05 level vs old render; eye check v8 vs v7 colour within 0.1 level, sharpness in the real band. |
| 3 | Encode evaluation | ✅ | (a) 480x360 direct evaluated through the Task 14 chain, rejected with numbers (MAD 3.1 vs floor 2.0-2.3, sharpness -14 / +13 %), left for a ruling as required. (b) h264_nvenc evaluated, rejected because the format differs (profile Main, extra_options bf=0). Writer and codec untouched; raw info.json/stream reported identical to v7 and real. |
| 4 | Result | ✅ | 1 worker 7.60 -> 3.46 s/ep (2.20x). 2 workers 3.66 -> 3.15 (1.16x), missed target reported honestly with the cause (single parent writer + record transfer). Caveat: before runs used the old look mix (see Minor M8). |
| 5 | Eye check | ✅ | pilot_v8_eye10_raw / _480 / _graspproj / _graspproj_chunkrel exist; /tmp/claude-1000/pilot_v8_eye10/ has contact_sheet.png, before_after.png, diff_vs_v7.json, stats.json, mp4s. |

## Quality verdict

**Approved with one Important fix requested** (clean stop of the one-ahead thread when the writer raises or on
Ctrl-C). The GPU post-processing is careful (cv2-exact kernel size and weights, BORDER_REFLECT_101, rounding
points matching the CPU chain, pixel-centre convention, state restore via PushAttrib + mjr_setBuffer) and is
covered by a strong GPU-vs-CPU test. The one-ahead generator is small and correct for order, determinism
and job exceptions.

### Points asked

**GL post-processing in MuJoCo's EGL context**
- State: depth/blend/cull/scissor/stencil enables, viewport and colour-buffer state are pushed/popped;
  program, VAO, texture units 0/1 and pack alignment are restored; mjr_setBuffer(OFFSCREEN) re-binds
  MuJoCo's FBO and read/draw buffers. MuJoCo's own render is unaffected in practice: the eye check over
  ~3000 frames is within 0.1 level of v7 and shadows still render after frame 1. Small gaps (M2, M3) below.
- Resources: textures, FBOs, programs and the VAO are never deleted explicitly. They are freed implicitly
  because mujoco's EGL `GLContext.free()` calls `eglDestroyContext` on an unshared context, which frees all
  its objects. This is correct but not stated (M1).
- GLSL 330 unavailable: there is no CPU fallback, because the CPU chain was removed. A missing GLSL 330
  raises PyOpenGL `ShaderCompilationError` (a RuntimeError with the compile log) at renderer construction:
  loud, not silent. That is acceptable under the EGL-on-NVIDIA-only constraint (NVIDIA gives a 4.6
  compatibility context). With `MUJOCO_GL=osmesa` it would fail. Report concern 3 covers this (M4).
- Several workers: each spawn worker owns its contexts and GL objects; nothing is shared across processes.
  Safe.

**One-episode-ahead thread (workers = 1)**
- Determinism and order: there is a single producer, a FIFO queue and seeds consumed in order. The thread
  does not change which episodes come out or their order. The semaphore keeps the producer at most one job
  ahead (≤ 2 records alive). There is no global numpy/random RNG use in simgen (grep). `emb`, `spec` and
  `grounding` are touched only by the producer thread.
- A job raising: the producer catches BaseException and forwards it, so the consumer re-raises it in order.
  Earlier results were already yielded once; there are no duplicates.
- Consumer stopping normally (n successes): `successes()`' finally calls `results.close()`. That joins after
  the current job, which is at most one wasted episode, never written. OK.
- Writer raising or Ctrl-C inside `write_dataset`: NOT stopped cleanly. See I1.
- Thread safety, MuJoCo and EGL: every GL call (context creation, `eglBindAPI`, make_current, render, post)
  happens inside the job, so in the producer thread only. The consumer never touches GL or MjData. One
  caveat: freeing still depends on refcount GC, so it happens in the producer thread unless the sim sits in a
  reference cycle (M5, pre-existing).

**Lens-blur compensation 1.1 -> 0.843 px**
- The arithmetic is right: the bilinear triangle variance is 1/6 face px², which is (1/6)(1/d²) output px².
  The extra at d = 0.5 is 0.5 px², and sqrt(1.21 - 0.5) = 0.843.
- It keeps 11b's argument consistent. LENS_BLUR_PX stays the calibrated density-1 value, the conversion
  lives in one place (`install`), the measured sharpness ratio is 1.03, and pilot_v8 green 101.6 / blue 80.4
  are inside the real p10-p90 bands (v7 97.4 / 77.6).
- The model is centre-only: off-axis faces are denser (0.55-0.8), so the periphery is slightly sharper than
  before. This is absorbed in the 1.03 ratio, and 11b measured the central 70 %. Fine.

**Tests**
- `test_gpu_post_matches_cpu_chain` is meaningful. It renders a shadowed checker scene with objects,
  requires std > 20 (not blank), uses a non-uniform per-channel gain and blur 0.85, and has tight bounds
  (max ≤ 2, mean < 0.1, > 1-level share < 0.1 %). A wrong flip, kernel, border or rounding would fail it.
- `test_cheaper_render_matches_previous` is meaningful through its sharpness bound. MAD < 1 is loose (a
  sigma change of ±0.1 gives only 0.13 MAD per the report), but the ±10 % sharpness bound catches a sigma
  error of about ±0.1. It would fail without the compensation (effective sigma ≈ 1.31) and with the 1/4 model
  (ratio 1.19). Both sides use the GPU path; the CPU equivalence is covered transitively by the test above.
- `test_one_worker_runs_one_job_ahead` is meaningful for one-ahead, order, job exception and close. It does
  not cover a consumer-side exception (gen.throw / writer failure, I1), and it relies on a 0.2 s sleep (M6).

## Findings

### Critical
None.

### Important
- **I1 — writer error / Ctrl-C leaves the producer thread running.** `grabette_simgen/cli.py:139-161` (calls
  `write_dataset(successes(), ...)`), `writer.py:93`, `runner.py:159-193`.
  - When `write_dataset` raises (LeRobot error, disk full, KeyboardInterrupt during save_episode), the
    `successes()` generator is never closed explicitly. Its frame stays alive in the traceback, so neither its
    `finally: results.close()` nor `_one_ahead`'s finally runs until GC or interpreter finalization.
  - Until then the daemon producer keeps running episode k+1, rendering with a live EGL context. It then
    either finishes or is killed at interpreter exit mid-job.
  - If the generator is finalized during interpreter shutdown, `t.join()` may block on a daemon thread that
    was stopped at finalization (≤ 3.13 behaviour). That is plausible, not reproduced.
  - No dataset corruption, no duplicate or lost written episodes; the run already failed. But this is not the
    "stopped cleanly" behaviour asked for, and it touches the GPU safety rule.
  - Fix (2-3 lines): `gen = successes(); try: write_dataset(gen, ...) finally: gen.close()` in `generate`
    (`contextlib.closing`). Add a test that `throw()`s into the `run_seeds(..., 1)` generator and checks that
    the thread count returns to baseline.

### Minor
- **M1** `fisheye.py:356-360` `close()`: add a one-line comment that the post GL objects (6 textures,
  4 FBOs, 2 programs, VAO) are freed with the unshared EGL context. Otherwise it reads as a leak.
  - If `_init_post` raises (shader compile), the half-built GLContext/MjrContext is left to GC.
- **M2** `fisheye.py:115` `_texture` sets `GL_UNPACK_ALIGNMENT = 1` and never restores it. This is
  harmless for MuJoCo, whose uploads are tightly packed, but it is inconsistent with the careful
  PACK_ALIGNMENT restore in `_post` (fisheye.py ~321-325).
- **M3** `fisheye.py:332` `glPopAttrib` runs while our `out` FBO is bound, so the restored `glDrawBuffer`
  is applied to our FBO, not MuJoCo's. It is valid only because the saved value is COLOR_ATTACHMENT0, and
  `mjr_setBuffer` right after fixes the bindings. Popping after `mjr_setBuffer` would be more robust.
- **M4** `fisheye.py:251`: PyOpenGL is now a direct import but only a transitive dependency of `mujoco`
  (pyproject.toml:12). Declare it, or note it.
  - The CPU chain no longer exists outside the test. A short comment that the renderer requires GLSL 330
    (EGL/NVIDIA) would make the failure mode explicit.
- **M5** `runner.py` / `floating.py:115-138`: the renderer is still freed by GC, not by an explicit
  `sim.full_frame.close()` at the end of the job. This is pre-existing.
  - With the producer thread it matters a little more. If the Simulation is ever in a reference cycle, the
    cyclic GC may free it in the main thread, or in the producer while the next episode's context is current.
    MjrContext's dealloc would then issue GL deletes against the wrong context.
  - An explicit close at the end of `run_episode` makes the "one thread owns GL" guarantee independent of GC.
- **M6** `tests/test_pool.py:56-59`: the `time.sleep(0.2)` then `started == [0, 1]` check is
  timing-dependent and could flake under load. Wait on an Event set by job 1 instead.
  - Also assert `len(threads) == 1`: all jobs on one thread.
- **M7** `fisheye.py:58`: the comment says "sigma 0.85 gives ... x 1.03"; the adopted value is 0.843
  (report table). Use the same number.
  - `fisheye.py:~19`: the module docstring line exceeds the file's usual width.
- **M8** Report §4: the "before" timings used the old look mix and the "after" timings the ruling's mix.
  Seeds 10-19 may draw different sources, so the 20-episode comparison is not strictly same-config. The
  report says so and states that the per-source render cost differs < 15 %. The claim stands, but it should
  be read as approximate.
- **M9** `fisheye.py:267-269`: the shared `vs` shader is deleted by PyOpenGL's `compileProgram` after the
  first link and then attached to the second program. This is legal GL (the name stays valid while attached),
  but fragile. Compile it per program, or pass validate and delete shaders manually.

## ⚠️ Cannot verify from diff
- Pool 156/163, solve 1000 18/20 and 2000 20/20, and the full suite (240 passed, 2 xfailed) were not re-run
  (per instructions).
- GPU tests (`test_gpu_post_matches_cpu_chain`, `test_cheaper_render_matches_previous`, the projection test)
  were not run here (no GPU tests allowed). The thresholds are as described.
- The style_pool.json diff being "only the spec hash" (file not read, per instructions).
- The timing numbers, the load averages, and the claim that raw info.json/stream are identical to v7 and the
  real data (artefacts exist; contents not inspected).
- Whether LeRobot's writer (consumer thread) uses any process-global RNG that could interact with the
  producer. Not found in simgen; LeRobot internals not audited.
- Whether gripette-sim's Simulation contains reference cycles (relevant to M5).
