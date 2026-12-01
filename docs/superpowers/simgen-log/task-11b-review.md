# Task 11b review (code diff 4d3fd15..1f15695, data assets excluded)

Reviewer checks run: targeted unit tests only, no rendering, GPU or network.
- `test_texture_library.py` (fetch, manifest, mix, parent stream, brightness, blue mask) and `test_realism.py`
  (`test_look_keeps_camera_stream`, `test_sample_look_deterministic_and_bounds_distractors`): 7 passed.
- `test_runner.py::test_pilot_rotation_jump_plan_fixed`, `::test_gripper_blocked_fails_episode`: 2 passed.
- Script (scratchpad `t11b_review/check.py`): manifest has 43 items (26 tables, 17 rooms). All ids are plain
  `[A-Za-z0-9_.-]`. All 5 zip items carry `member_sha256`. `Generator.spawn(3)` children 0 and 1 equal
  `spawn(2)`'s, and the parent state is untouched. `real_ranges` of s1-s3 gives table level [179.0, 204.1], table
  std max 22.0 and sky level [90.8, 129.0]. Gain and clipping were measured for every library table (see I2).
- Eye-check artefacts are present in `/tmp/claude-1000/pilot_v6_eye10/` and
  `sim_data/pilot_v6_eye10_{raw,480,graspproj,graspproj_chunkrel}`. `variants.png` was viewed.

## Spec verdict

| # | Requirement | Verdict | Note |
|---|---|---|---|
| 1 | Blue-box environment s3 | ✅ (with Important I3) | Repo size was queried first. The download was a subset (2.5 GB). The true fps (~28) was measured. Grounding needed only config (a task file with the tray colour and size as input, no blue special case) plus a generic meta field. s3 was built, and its tray colour is not used: s3 `object_rgba` holds the cube only and the sim tray borrows s1/s2's green (tested). The table-extent rules are unchanged. The fps mislabel was found but not corrected (I3). s3 quality is weak (10/32 registered), which the report states honestly. |
| 2 | CC0 library | ❌ (tone sub-part only) | Done: 26 tables + 17 rooms, 119 MB, outside git, CC0 manifest with sha256, and an idempotent, hash-checked `simgen library fetch`. Downloads are images only and decoded by OpenCV, never executed. Physical tile scale is set. Fails: the "look like the wrist camera" normalisation forces every table to mean grey 179-204. Dark woods and black laminate come out channel-clipped orange or light grey, so the "light and dark" set the brief asks for collapses to light tables only (I2). |
| 3 | Look mix | ✅ | `look_mix` knob with 0.5 / 0.2 / 0.3. s1:s2 are weighted by real episodes. Library table and room are drawn independently. Draws are deterministic per seed. Geometry and parent-stream draws are independent of the look (tested); see the stream analysis below. The no-s3 fallback exists only as a comment, which is fine while s3 exists. Caveat: library completeness (I1). |
| 4 | Eye check | ✅ | 10 episodes with Task 14 conversion, all artefacts present, look sources reported, and colour stats per source vs the matching real set. Only 2 library episodes were in the 10, so the library brightness claim rests on 2 samples. |

## Quality verdict

**Approve with fixes (I1-I3).** The code is minimal, commented and in the existing style. The stream change is
correct, and the fetch is safe. Three Important issues: library-dependent non-determinism, the tone rule that
erases dark tables, and the s3 fps.

## Specific judgements

**Seed-stream change (randomize.py:172).** `crng, lrng, drng = rng.spawn(3)`:
- `SeedSequence.spawn` is counter-based and does not advance the parent bit generator. Children 0 and 1 are
  identical to the old `spawn(2)`, so the camera and look streams keep their Task 11a draws (verified by script
  and by `test_look_keeps_camera_stream`).
- Distractors now draw only from `drng`. The parent stream (camera jitter, then the runner's style draw) is
  therefore independent of the look and its table extent (`test_look_does_not_shift_the_parent_stream`).
- Procedural tasks keep `drng = rng`, so they are unchanged.
- The change is correct and deterministic. It changes every from_demos episode vs 4d3fd15, which the report
  states. The pool kept the same 156 styles and the solves pass.

**Re-pinned tests.** Neither is weakened in what it guards.
- `test_pilot_rotation_jump_plan_fixed` now builds episode 76's style directly. The guarded behaviour is still
  exercised: the cut happens in `sampling.demo_path` (called by `episode_style`), and the test still asserts the
  cut (`t[-1] < 6.0`) and the 8.33 deg/frame plan bound. Two things are lost: the "seed 3 → episode 76" pairing
  through `nearest_styles`, and the tiny style jitter. Neither is part of the regression.
- `test_gripper_blocked_fails_episode` injects the same box with the same assertions; only the seed changed. It
  is still seed-fragile, as before (Minor m6).

**`simgen library fetch` (texture_library.py:74-112).**
- The sha256 of the downloaded bytes is checked before anything else (before unzip and decode). Nothing is
  written on a mismatch.
- The zip is read in memory, and only the named member is extracted and checked against `member_sha256`.
- Each file is decoded once by OpenCV, then written atomically (`.part` + replace).
- Idempotent: present + hash ok means skipped, and a damaged file is fetched again (tested).
- Content-type is not checked, which is fine because the bytes are hash-pinned and then decoded as an image.
- Paths come from the manifest in git, and all current ids are safe. The code itself does not validate
  `kind` / `id` (Minor m1).
- Runtime use (`load_library`, `_tile_raw`, `_hdr`) checks only that files exist, not their hashes; see I1.

**Look-mix independence.**
- Source, set, library table, room, levels, yaw, jitter and borrowed object colours all come from `lrng`.
- Distractors come from `drng`. Scene geometry (`sample_scene`) is drawn before and is unaffected.
- The only look → geometry coupling is the distractors' table extent, which the brief allows.
- Library looks use task.yaml's rect. The colliding table keeps task.yaml's extent.
- The claim holds, except that the library draw depends on how many library files are present (I1).

**s3 at the labelled 50 fps (concern 2).**
- In the build, fps enters only through `cam0_poses(..., dt * fps)` (realism_build.py:544, 569).
- `0.06 s × 50 = 3` frames instead of `0.06 × 28 ≈ 1.7`. That is a ~1.3-frame (~46 ms) camera-pose lag. At wrist
  rates of 30-90 deg/s it gives a 1.4-4 deg pointing error, which is ~6-25 mm misprojection at 0.3 m.
- That blurs and shifts each episode's mosaic. It is real but mostly tempered: the best-view score favours sharp,
  slow frames.
- The dominant cause is texture. s1 registered 41/41 and s2 22/22, all by SIFT; s3 registered 1 by SIFT and 9 by
  ECC, with `reg_err_mm_p50` NaN. The s1/s2 cloth is a dense quilt pattern; s3 is low-feature white marble.
- Verdict: the fps mislabel is a plausible secondary contributor, not the main explanation for 10/32.
- Smallest correct fix inside simgen: a time-base override on `simgen ground` (e.g. `--fps 28`), recorded as the
  grounding meta `fps`.
  - Use it for every seconds↔frames conversion: debounce, vision / tray windows, `t_*_s`, `grip_traj`,
    `cam0_poses`.
  - Keep the labelled fps for video seeking (localize.py:554 maps pts to frame index with info.json fps).
  - realism_build `Session` should take `self.fps` from `g.meta["fps"]` instead of `_clean()`.
- Editing the derived clean dataset's `info.json` is **not** a correct shortcut: localize.py:558-560 seeks and
  indexes frames with that fps, so frame indices would break.
- A rig-level hack (s3 `cam0_time_offset_s = 0.06 × 28/50`) would fix only the build's pairing. It encodes a
  wrong unit in a physical parameter, so it is not recommended.

**Library tone (concern 3).** Yes, it squashes brightness. `table_tile` (texture_library.py:145-154) applies a
pure gain to a level drawn in [179, 204], which is the real *table texture* range (white quilt, white marble).
Measured per table:

| Table | Native grey | Gain | Pixels with a channel clipped | Result |
|---|---|---|---|---|
| Plastic006 (black laminate) | 7.7 | 23-26× | 24-48 % | blue-grey ~175-200, noise amplified |
| lacquered_cherry_wood | 32 | 5.6-6.3× | 61-86 % | orange |
| wood_table_001 | 35 | 5.2-5.9× | 84-94 % | orange |
| stained_pine | 60 | 3.0-3.4× | 84-98 % | orange |
| coated_pine | 65 | 2.7-3.1× | 82-94 % | orange |
| wood_table_worn | 55 | 3.3-3.7× | 69-92 % | orange |

Mean chroma rises (stained_pine 0.62, coated_pine 0.79). `variants.png` confirms it: stained_pine, coated_pine
and lacquered_cherry are saturated orange, and Plastic006 is light grey.

The brief asked that the *rendered wrist frame* mean/std fall in the real range (real per-episode grey 111-150).
The table texture range is a much stricter proxy, and it removes the dark half of the library.

## Findings

### Critical
None.

### Important

- **I1 — Library looks are non-deterministic across machines.**
  - Where: realism.py:169-172 and texture_library.py:116-128.
  - `load_library` lists only the manifest items present on disk. `sample_look` then draws
    `rng.integers(len(lib["tables"]))` and `len(lib["rooms"])`.
  - A partial or pruned library (an interrupted fetch, or a colleague with an older manifest) silently changes
    which table / room every library episode gets for the same seed. `spec_hash` does not cover this.
  - Files are not hash-checked at use, so a replaced file is used silently.
  - A missing library fails only when the first library look is drawn, mid-run.
  - Fix: `load_library` raises unless every manifest item is present, naming `simgen library fetch`. Optionally
    hash once per process (~0.3 s for 119 MB). Validate up front in generate when `look_mix` has a library source.
- **I2 — Library tone rule erases dark tables and clips them orange.**
  - Where: texture_library.py:145-154, realism.py:117-127, 173-175.
  - Table level is drawn in the real table-texture range [179, 204] by pure gain. Dark woods take 3-6× gain with
    60-98 % of pixels clipped in a channel, which gives saturated orange. Black laminate takes 23-26× and comes
    out light grey.
  - This defeats the brief's "light and dark" selection. It also targets the wrong statistic: the brief asks for
    the *rendered wrist frame* mean/std in the real range (111-150), not the table texture.
  - Smallest fix (pick one; user decision):
    - (a) Keep each asset's relative brightness: one common exposure per asset family, level =
      clip(native × e, L_lo, 204), with L_lo low enough for dark wood (e.g. ~70-90). Check the rendered-frame mean
      over a few library episodes against 111-150.
    - (b) Draw the level per episode from a wider range, and apply the gain on luminance with a highlight
      roll-off (or in linear space) so channels do not clip.
  - Also add a test on the rendered-frame mean, not just the drawn level.
- **I3 — s3 grounded and built at the labelled 50 fps (true ~28).**
  - Where: grounding.py:156, realism_build.py:544/569.
  - The cam0 pose pairing lags ~46 ms, which smears the s3 mosaic and panorama (a plausible secondary cause of
    10/32 registration; marble texture is the main one).
  - Every `t_*_s` / window in `grounding_s3_20261013.json` is 1.79× off. That is harmless today (look only), but
    the file sits in git next to real groundings and invites misuse.
  - Fix: the `--fps` time-base override described above. The labelled fps stays for video seeking. Then rerun
    `ground` + `build` for s3 only (s1/s2 cache keys unchanged).
  - At minimum, record the true fps in the s3 grounding meta / a comment in `ground_s3_task.yaml`.

### Minor

- m1 texture_library.py:53-56: `item_file` trusts `kind` / `id` from the manifest. Assert
  `kind in {"table","room"}` and an id pattern (`[A-Za-z0-9_.-]+`) in `fetch` / `load_manifest`. Low risk: the
  manifest is in git.
- m2 texture_library.py:157-158: `_hdr` caches up to 24 × 25 MB float32 equirects per process (17 rooms ≈
  425 MB/worker, ~1.7 GB at 4 workers). `_library_images` (maxsize 4) and `_exposure` are keyed on per-episode
  random levels and yaw, so they almost never hit, and `room_ldr` tone-maps a full 2048×1024 float image every
  library episode. Consider caching a smaller (e.g. 1024×512) HDR, since `sky_faces` downsamples anyway.
- m3 realism_build.py:103-105: `colour_class` = argmax of RGB. Generic enough for red / green / blue, but a
  yellow / orange object would be classed red. Fine for now; it is worth a note in the docstring.
- m4 s3/look.json: `"reg_err_mm_p50": NaN` is non-standard JSON (Python accepts it, strict parsers do not). Write
  `null`.
- m5 The library includes near-task colours: `gingham_check` is light green (tray colour; `fabric_pattern_07` was
  dropped for the same reason), and `waffle_pique_cotton` is saturated orange-yellow (close to the red cube's
  hue). Consider dropping or re-checking them for the same reason as the 4 already pruned.
- m6 test_runner.py:1251: the gripper_blocked regression is still seed-pinned. A future stream change will need
  another re-pin. Pinning the style directly (as the rotation test now does) would make it robust.
- m7 test_texture_library.py: "library targets inside the real range" checks only the drawn level, not the
  rendered frame (see I2).
- m8 task.yaml: the no-s3 fallback (0.6 / 0.4) is only a comment. That is acceptable, but `sample_look` raises if
  s3 is missing (realism.py "no asset set"), so a colleague without s3 gets an error, not the fallback. That is
  the intended explicit behaviour, but say so in the comment.

## ⚠️ Cannot verify from diff

- The generate slowdown (10.9 s/episode vs 4.16 s) is attributed to machine load. Per-episode library work
  (full-size `room_ldr` tone-mapping, uncached `_exposure`) adds some, but should be well under a second. It needs
  a timed rerun on an idle machine.
- Pool 156/163, solve 1000 18/20 and 2000 20/20, full suite 232 passed after the re-pins. These are taken from
  the report (not rerun, per instructions).
- s3 grounding numbers (64/79 kept, tray vision 59/64) and the claim that s1 / s2 assets are byte-identical:
  the grounding JSON was not read, per the rules. The s1/s2 cache-key logic in the diff (colours ==
  DEFAULT_COLOURS → old key) is consistent with that claim.
- Whether other seed-pinned tests outside the two re-pinned ones now pass for different reasons after the stream
  change was not checked.
- That the HF raw-repo size query happened before any download, and that disk stayed ≥ 40 GB, is per the report
  only.
