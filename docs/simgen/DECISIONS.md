# grabette-simgen: decision record

`grabette-simgen` (`libs/grabette-simgen`, CLI `simgen`) generates MuJoCo training episodes for the Grabette task
"put the red cube in the green box". Its output uses exactly the LeRobot format of the real data, so sim and real data can be co-trained.
Pipeline: **grounding** extracts scene and hand-motion statistics from the real demos (`simgen ground`).
A **style pool** keeps the demo styles that succeed in sim (`simgen style-pool`). Each episode samples a **scene** from the
grounding and **randomizes** it (look, light, distractors, camera mount). Then **motion warping** fits a real demo's hand path to the new
scene. **Physics + checks** reject bad episodes. The **writer** exports the clean-stage LeRobot schema, which then goes through the
same converters as the real data (resize 480x360, grasp projection, chunk-relative stats).
The long-term goal is fully automated real2sim: no dimensions typed in by hand.

Each entry: **decision**, then *why*, then the key number. Only decisions still in force are listed.
Sources: the design spec and plan in `docs/superpowers/`, the task specification `libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray/task.yaml`
(its comments cite the task reports) and the module constants.

---

## 1. Data format and conversion

- **The output is the real pipeline's clean stage, field by field.** It has `observation.images.cam0` (960x720 H.264, 30 fps),
  `action` float32 (8,) `[x,y,z,ax,ay,az,proximal,distal]`, `observation.state` (2,), `is_lost` (always 0) and the LeRobot index columns.
  *Why:* sim data then enters the pipeline at the same point as real data, and the converters run unchanged. A synthetic-only
  conversion path is an explicit anti-goal. A test checks the schema against the real `meta/info.json`.
- **`action[t]` = pose at frame t (not t+1).** The gripper part of `action[t]` equals `observation.state[t]`. *Why:* measured on the real clean data;
  the "t+1" rule in the spec came from the legacy collector and was wrong.
- **Pose convention: re-anchored.** Frame 0 of every episode is `[0,0,0,-1.209,1.209,-1.209]`, i.e. `T_anchor·T0⁻¹·T_t`, with rotations as rotvecs.
  *Why:* the real clean data does the same.
- **Gripper sign map: sim proximal = −real proximal; distal sign is unchanged.** *Why:* one sim convention. The new URDF closes proximal toward +, so the scene
  generator flips that hinge, and `writer.sim_grip_to_real` stays a single negation.
- **Task string = the real one, `put the red cube in the green box`.** *Why:* sim and real share one language instruction.
- **Finger-sensor noise is added to the recorded grip channels only.** The noise is white, real step noise / √2 (proximal 0.00227, distal 0.00090 rad before the division).
  *Why:* noise-free sim fingers made the grasp-projection segmenter miss the close.
- **Leading and trailing rest are trimmed in the record only.** The first 0.25 s of the leading rest is dropped, and all of the trailing rest. *Why:* sim episodes were
  rest-heavy (start rest p50 0.47 s vs real 0.23 s; end rest 0.80 vs 0.00 s). Plan, execution and success check are unchanged.
- **Encoding stays libx264 with LeRobot's settings at 960x720. NVENC and direct 480x360 generation were rejected.** *Why:* NVENC changes the
  stream format (profile, `extra_options`). Rendering directly at 480x360 moves the final images past the codec floor (MAD 3.1 vs 2.0–2.3).
- **Only successful episodes are written.** Failures are counted by reason. `meta/simgen.json` records the spec hash, the seed and the per-episode
  randomization.

## 2. Grounding and frames

- **Level start frame L.** The table plane is fitted to the frame-0 depth image. L's origin is the table point below the camera, z is the table normal, and x is the optical
  axis projected on the table. *Why:* every placement is relative to the episode's start pose and the real table. The IMU is not used,
  because it is not always recorded.
- **Pose frame = Orbbec Gemini 305 `dcam_left`, not `oak_l`.** It is read per dataset from the recordings (`rig.py`) and stored in the
  grounding meta. *Why:* the datasets come from a Gemini 305 rig. The old `oak_l` assumption was off by (−30.5, −2.45, +1.79) mm.
- **RPi KB8 intrinsics come from the recordings.** All 180 episodes ship the same file (f 512.34, c (639.45, 495.86)). *Why:* the old sim
  intrinsics (f ≈ 538) did not match, and the error looked like a SLAM scale error.
- **One rig-wide hand-eye correction for `dcam_left`** (`assets/rig_corrections.json`): dR ≈ (1.16, 0.59, 0.87) deg,
  t ≈ (18.4, −3.0, −13.5) mm, and cam0 time offset +0.06 s. SLAM scale is left at 1. *Why:* measured on a ChArUco board. dt also minimizes the
  vision drift on the red-cube data. It replaced an earlier per-device translation-only fit.
- **The cam0 mount rotation is measured per unit** (`assets/cam0_mounts.json`): 14aafbf5 (−0.47, −2.07, −0.75) deg, 35ed8c08
  (−3.99, −0.06, −1.03) deg. It is fitted on the persistent gripper-body edges in the real images. *Why:* it removed a 21 mm forward bias in cube localization;
  |vision − fingertip| p50 went from 20.8 to 10.1 mm.
- **The cube pose comes from vision** (colour detection in the wrist images, [grasp − 2.0 s, grasp − 0.3 s]). The fingertip midpoint is the fallback.
  *Why:* the fingertip estimate was ~2 cm off and capped replay at 68%.
- **The grasp relation (`grasp_T_obj`) is taken at the contact frame,** not at the grasp-detection frame. *Why:* the detection frame is ~0.28 s
  before contact with the jaw still open. That gave deep, off-centre grasps. The fix brought the pool from 87 to 156 styles.
- **The tray shape is estimated from the wrist videos.** The estimate is a square: outer rim 122x122 mm, base 110x110 mm, height 48 mm, wall 3 mm (assumed).
  Its yaw is defined mod 90°. The tray pose comes from vision around the release.
  *Why:* there are no user-entered dimensions (real2sim goal). The joint silhouette fit is within ±5 mm L/W and ±3 mm H, and it fits far better than the earlier blue tray.
  Replay went from 125/163 to 143/163.
- **Grounding acceptance: ≥ 80% of episodes kept.** Red cube: 163/177 kept.

## 3. Motion and grasp

- **Fingertip pinch grasps, not power grasps.** *Why:* the demos are fingertip grasps, and the first power-grasp skill drove the Grabette into the table.
- **Each free-space phase warps the style demo's own 6-DoF hand path** (MimicGen/DemoGen style): reach + push in the cube frame,
  carry and retreat in the tray frame. A start correction fades out with a minimum-jerk weight. The final approach is exactly the demo's
  object-relative approach, and the release pose relative to the tray comes from the demo. *Why:* the earlier straight constant-velocity segments looked
  artificial. Humans move along curved, near-minimum-jerk paths (bell correlation 0.86/0.90) and rotate during the carry (median 44°).
- **Fallback: per-segment minimum-jerk timing with no corner blending.** It is used when the correction is too large (> 0.6 of the chord or > 45°), when
  clearance breaks, or when there is no vision tray pose. *Why:* simplicity. It covers a minority of phases (reach 12.8%, carry 7% when measured).
- **Demo timestamps are kept.** A phase's time is scaled by the path-length ratio, clamped to [0.7, 1.5], with a segment-time floor. *Why:* speeds stay human,
  and mismatched draws cannot create velocity spikes.
- **The style is drawn among the k = 5 pool demos nearest the sim scene geometry.** *Why:* this keeps the warp corrections small while preserving diversity.
- **Sequential close at rest:** reach → 0.3 s pause → the demo's own closing ramp → 0.2 s settle (+ 0.1 s hold) → lift. *Why:* grasp
  projection turns the closure into one step. A step fired at rest is easier to learn than one fired while the hand moves.
- **The warped carry starts at the demo's lift-off** (3 mm / 1° from the contact pose). *Why:* the sim close replaces the demo's
  contact-to-lift-off segment. A looser 1 cm / 3° threshold started the carry at 0.18 m/s.
- **Each warped phase is eased over 0.2 s at its boundaries,** with a C2 time map. The reach start is not eased (its speed there is already small). *Why:* removes the speed jumps
  at phase boundaries. Cost: +1.1 s per episode.
- **Gripper actuation: ramped close of 0.4 s under a 1.6 N·m torque cap; open ramp 0.4 s.** *Why:* a step close flung the cube.
- **Demo paths are cut at SLAM tracking glitches** (> 30° in one sample). *Why:* one demo's 116° glitch caused 55° per-frame jumps in the plan.
- **Distractors avoid the objects and the hand's path** (0.12 m from the start → cube → tray path and from the object footprints).
  *Why:* a gripper rubbing a distractor produced rotation jumps and failed solves.
- **The physics table keeps the fallback extent (0.8 x 1.2 m); the visible table uses the look's extent.** *Why:* some demo hands pass over the real
  table edge. Cutting the collision box there caused penetration failures (pool 153 vs 156).
- **`replay-real` replays the real pose path plus the recorded finger angles,** with one global lag (58 ms) and no per-episode tuning.

## 4. Physics checks and gates (never loosened to pass)

| Check | Gate |
|---|---|
| Gripper vs table, all mesh vertices (visual included), every recorded frame | fail `table_penetration` if > 1 mm below the table top |
| Gripper pushed off its plan | fail `gripper_blocked` if root rotation > 30° from plan |
| Picked object | fail `not_lifted` if it never rises 5 cm |
| Success predicates | cube `inside` tray, `released`, `settled` (vel < 0.02) |
| `check` | objects settle in < 1 s, spawn penetration ≤ 1 mm |
| `replay-real` | ≥ 80% (test subset of 20: currently 16/20, at the gate exactly; all 163: 143 = 88%) |
| `solve` (held-out seed blocks 1000 and 2000) | ≥ 18/20 each (currently 18/20 and 20/20) |
| Style pool | a demo style is kept if it succeeds on 5/5 sim scenes: 156/163 |
| Wrist view (`test_wrist_view`) | 0/131 camera poses see inside the gripper |
| Fisheye projection | ≤ 0.5 px vs analytic KB8 |

*Why:* a failure is a signal about the spec or the model, not a threshold to tune. When a gate misses, the work stops and is reported,
and the call is made explicitly (e.g. accepting the solve rate under the stricter `gripper_blocked` gate).

## 5. Visual realism

- **Looks are built from the demos** (`simgen realism build`). Each recording session yields a real tablecloth mosaic with its table extent,
  a room panorama used as the skybox (floor hidden), object colours, lens vignette (beyond 70° off-axis) and per-channel tone. *Why:* procedural
  colours looked nothing like the real wrist view. With these looks, colour is within ~1–2 levels of real.
- **Look mix per episode: green_box (s1, s2) 0.6 / blue_box (s3) 0.1 / CC0 library 0.3.** *Why:* real looks dominate; the library
  adds diversity. blue_box was lowered from 0.2 because its look registers poorly. The mix is a knob for co-training sweeps.
- **s3 = the white-table kitchen of the red-cube blue-box dataset.** It supplies table, room, tone and cube colour; the sim tray stays green. It is grounded at its
  true ~28 fps, not the labelled 50.
- **CC0 library: 24 tables + 17 rooms (Poly Haven, ambientCG).** It is fetched with `simgen library fetch` and sha256-checked at load. A missing or partial
  library is an error, not a silent fallback. Library tables keep their relative brightness (dark woods kept, floor 100).
- **Full-frame fisheye.** Up to 5 cube faces are rendered as partial tiles into one atlas, then remapped once with the rig's KB8 to 960x720. *Why:*
  the real lens sees beyond 90°.
- **Lens blur: 1.1 px equivalent.** At render face density 0.5 the explicit sigma is 0.843 px. *Why:* it matches the sharpness of the real wrist images.
  Library rooms were too sharp without it.
- **Object colours are jittered per episode:** ±3° hue, ±8% saturation/value.

## 6. Camera

- **Only the wrist RPi fisheye (cam0) is simulated.** The depth camera is used for SLAM and grounding only.
- **Camera jitter per episode: position uniform ±2 mm per axis; rotation = a measured unit mount + uniform ±1° per axis.**
  *Why:* 2 mm is a plausible build tolerance. The former ±1 cm put the camera behind or inside the housing. ±4 mm already fails the
  wrist-view test in 48/131 cases.
- **The camera's own module mesh is hidden in the render (geom group 5), and the near plane is 5 mm.** *Why:* the optical centre lies inside the module
  mesh. The old 20.7 mm near plane cut the housing open and showed the Orbbec behind it (the "navy patch").
- **The model's mechanical parts match the real gripper outline** (IoU ~0.91 per unit). The bottom-right "real-only" patch was a measurement
  artefact: a dark, textureless room corner counted as static. It was not missing geometry.

## 7. Lighting

- **Light rig per episode:** a key light (always on, casts a shadow), 2 side lights (each on with p 0.5), a bounce fill from the table and headlight ambient.
  Lamps are directional or (80%) spot lamps, with at most 2 shadow casters. *Why:* the housing rendered far too dark (75 vs real 161) under a single fixed light.
- **Room regimes:** bright vs dark room, drawn with each look's real dark-room share (s1 0.46, s2 0.77, s3 0, library 0.40). The skybox is
  toned per look to the real bright room and dimmed in the dark room. *Why:* the real sessions mix both regimes. Auto-exposure then shows a
  darker room and a brighter housing.
- **Calibration knobs:** `table_light` 1.08, dark-room `sky_scale` 0.65. These are calibrated, not physical, because the sim has no auto-exposure.
- **Spot lamps stay ≥ 0.4 m from the hand's path.** *Why:* this bounds the within-episode brightness swing.
- **Result:** housing and frame exposure within ~4 levels of real at the median for s1/s2.
- **Proposed, to confirm (1 Dec):** accept s3 at housing +7 / frame −4 (about 1 standard error of a 30-episode median) and re-measure it on
  the 500-episode pilot; keep the sim brightness spread (2–3x the real one) as augmentation.

## 8. Randomization and reproducibility

- **An episode is fully determined by (spec hash, embodiment, seed).** One parent RNG is seeded by the seed.
  Sub-systems draw from **spawned child streams**: camera mount, look, distractors, light rig (spawned last). Finger noise has its own stream
  `[seed, 0x5E4]`. *Why:* adding or changing one randomization does not shift every other draw, so earlier episodes stay
  comparable. Unset new spec fields are dropped from the hash, so old hashes still hold.
- **The style pool is a committed artefact tied to its inputs.** `style_pool.json` records the grounding sha256 (a mismatch is an error) and the spec
  hash (a mismatch is a warning). It is re-swept after every spec change (`simgen style-pool`). *Why:* the whitelist must be reproducible.
- **Look assets are committed with provenance** (`realism/index.json` holds the sha256 of every file). Look builds are bit-identical between runs.
- **Known non-determinism:** GPU rasterization differs by a few pixels from run to run. Actions, states and randomization are identical across worker
  counts.

## 9. Performance

- **Fisheye faces at half density, with remap, blur and gain done on the GPU,** and one episode rendered ahead while the writer encodes. *Why:* about 2.2x faster
  per worker, with images at the codec floor vs the old render. Current figure: **~3.2 s/episode on 1 worker**.
- **Multi-worker scaling is limited by the single LeRobot writer in the parent:** 2 workers give 1.16x. Per-worker shards would fix it but are not done.

## 10. Process constraints

- **GPU/EGL safety:** `MUJOCO_GL=egl` with the NVIDIA EGL vendor file. Run one render-heavy job at a time, with ≤ min(4, ncpu − 6) workers, 1 thread each, nice 10.
  *Why:* parallel EGL jobs falling back to the AMD display GPU froze the laptop twice.
- **Packages simgen does not modify:** `gripette-core`, `gripette-sim`, `openarm_gripette_simu`, `grabette-postprocess`, `grabette-dataset-tools`,
  `grabette-chunkrel`. Changes there go through their owners (see [WORKSTREAMS.md](WORKSTREAMS.md)). The real-robot URDF and control frame are
  handled outside simgen.
- **Gates and predicates are never loosened to make a run pass.** A miss is reported with options.
- **Datasets live outside the repo** (generated `sim_data/` next to the checkout, the real clean data, the texture library under
  `SIMGEN_TEXTURE_LIBRARY`). Hub uploads, cloud training jobs and robot rollouts each need an explicit go.
- **Never read `imu_data.json` directly.**

---

## Known limits and accepted differences

- **Episodes are longer than real:** ~9.2 s vs 5.9 s p50. Most of the gap is the sequential close block (+1.7 s) and the release pause (+1.4 s).
- **The closure step fires at rest in sim.** In real data it fires ~0.77 s before contact while the hand moves. This is accepted; co-training is expected to absorb it.
- **Open fingers sit at 0 rad in sim.** Real operators hold them partly closed. Accepted, since finger detail does not matter for this pick-and-place.
- **Replay-real is 88%,** and the 20-episode test passes with no margin. The 4 subset failures are `not_grasped`.
- **Strict xfails:** `test_grasp_is_pinch` (the demo hand-to-cube relation is ~27 mm deeper than a fingertip pinch; cause not established) and
  `test_real_vision_grounding` (vision spread p50 5.4 mm > 5 mm).
- **The hand-eye correction was measured on a different unit.** A dcam_left/right swap is suspected. 35ed8c08 keeps a −8.5 mm lateral vision bias.
- **The tray is estimated, not measured** (±5 mm L/W, ±3 mm H; wall assumed).
- **Unmodelled parts:** the camera flex cable and the finger sensor cable. Both are static and accepted for now.
- **The s3 look registers poorly** (featureless marble; much of it is filled by repetition). Its exposure is housing +7 / frame −4.
- **The physics table (fallback extent) and the visible table (look extent) differ.** Accepted.
- **Solve seeds 1002 and 1017 fail on frame-0 start penetration.** This comes from their grounded start poses.

## Open items

- 500-episode pilot with the current looks and lighting. Convert it, compare with real, then run the pilot co-training: real-only vs real + sim.
- Re-measure the s3 offsets and the sim brightness spread on that pilot.
- Shorten the release pause and/or the close block, if the pilot suggests it.
- Per-worker dataset shards plus aggregation, for scale-up.
- Measured or reconstructed tray dimensions; corrected URDF / hand-eye (dcam swap).
- Approach direction and pre-grasp distance are measured at grasp detection but applied from the contact pose (parked).
- A latent flake in the synthetic replay roundtrip (weld sag ~1.2 mm).
- CI on machines without the texture library: needs a skip marker.
- Remaining plan tasks: `render-compare`, the OpenArm + Gripette embodiment, and the `simgen-author` agent skill.
