# Global constraints (binding on every task) — copied from the plan

- New uv workspace member `libs/grabette-simgen`, package `grabette_simgen`, console script `simgen`. Workspace members glob `libs/*` already covers it.
- `requires-python = ">=3.12"`, `mujoco>=3.6`, `lerobot[dataset]>=0.6.1,<0.7.0`, workspace deps `gripette-sim`, `openarm-gripette-simu`; test extra: `pytest>=8`, `grabette-dataset-tools`.
- Do not modify `libs/gripette-sim`, `libs/gripette-core`, `robots/openarm/openarm_gripette_simu` beyond additive changes the task explicitly lists; their existing tests stay green.
- Ruff gate: `select = ["E4","E7","E9","F"]` (root pyproject).
- Commands cwd-independent with absolute paths. WT=/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen
  Test: `uv run --project $WT --package grabette-simgen --extra test pytest $WT/libs/grabette-simgen/tests -q`
  No `cd`, no shell redirection (`>`, `2>&1`), no heredocs, no pipes to grep: write helper scripts to files instead.
- Never read any `imu_data.json`.
- Output schema = clean stage, must match `/home/steve/grabette-work/put_red_cube_green_box/pipeline/clean/meta/info.json`: `observation.images.cam0` video (3,720,960) H.264 30 fps; `action` float32 (8,) names `[x,y,z,ax,ay,az,proximal,distal]`; `is_lost` float32 (1,) names `[right_is_lost]`; `observation.state` float32 (2,) names `[proximal,distal]`; LeRobot index columns. **CORRECTED (Task 8 finding, verified on real clean data): `action[t]` = `[pose[t], grip[t]]` — the pose AT frame t (action[0] is exactly the anchor `[0,0,0,-1.209,1.209,-1.209]`), and action's gripper part equals `observation.state` at t. The earlier "action[t] = pose[t+1]" (from the legacy collector) was wrong for the clean stage.**
- Pose convention of clean data: every episode's frame-0 action is `[0,0,0,-1.209,1.209,-1.209, …]` — position 0, constant anchor rotation `R_anchor = rotvec(-1.209,1.209,-1.209)`; recorded pose = `oak_l` re-anchored: `T_anchor · T0⁻¹ · T_t` (rotation as axis-angle rotvec).
- Gripper channel convention of clean data: proximal ∈ [0.07, 1.56] rad (0 = open, positive = closing); distal ∈ [−0.005, 1.30]. Floating scene's `proximal` joint range is [−π/2, 0] → writer maps sim→real sign.
- Cameras: only the wrist RPi KB8 fisheye (`gripette_sim.camera.FisheyeCamera`), rendered via `Simulation.render_camera(out_size=(960, 720))`.
- Determinism: an episode is fully determined by `(spec hash, embodiment, seed)`.
- Red-cube reference data (local): clean `/home/steve/grabette-work/put_red_cube_green_box/pipeline/clean`, raw `/home/steve/grabette-work/put_red_cube_green_box/raw`, depth hub repo `glannuzel/put-red-cube-in-green-box-raw`. Integration tests needing them must `pytest.skip` when absent.
- Design doc (authority): $WT/docs/superpowers/specs/2026-11-27-grabette-simgen-design.md

## Controller rulings
- SceneSample field is `table_h0` (start oak_l height above the table, metres) everywhere (not `table_height_L`).
- `extract_grounding(clean_root, raw_repo: str | None, cache_dir, planes: dict | None = None)`; if raw_repo is None, `planes` must be given.
- `frames.level_frame_from(n, h0) -> T_cam0_L` (no T0 argument): `n` (table normal, pointing table→camera) and `h0` (camera height above table) are expressed in the frame-0 `oak_l` frame (OpenCV optical: x right, y down, z forward), exactly as the depth-plane fit yields them; L origin = table point below the camera, z = n, x = optical axis projected on the table.
- Authorized additive change to gripette-sim: extract `inline_scene_xml(scene_xml: Path) -> str` from `gripette_sim.simulation._load_model` (pure refactor; `_load_model` calls it; behaviour identical; gripette-sim tests stay green). simgen uses it instead of any monkey-patching.
- Scene conventions (Task 2): box `size` = full edge lengths; object body origin = footprint centre on the table; yaw in radians in code (degrees only in YAML `yaw_deg`).
- SceneIndex gripper info (Task 4): Embodiment protocol gains optional attributes `gripper_root_body: str | None` and `finger_tip_geoms: tuple[str, str] | None` (read with getattr default None). build_scene fills `SceneIndex.gripper_bodies: list[int]` (root + all descendants; empty if None), `SceneIndex.finger_tip_geoms: tuple[int,int] | None`, and `SceneIndex.spawn_z: dict[str, float]` (object body z in world at build time). For the floating scene (Task 5): gripper root `grabette_root`, finger-tip collision geoms are the ones on meshes `grip_soft_tip_r` and `distal_soft_tip` (name them in the stripped scene if unnamed).
- Grasp-point helper `grasp_point_in_oak() -> (4,4)` lives in `grabette_simgen/frames.py` (created in Task 5), reused by Task 8.
