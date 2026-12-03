"""Task 28 dataset check: a camera-frame dataset vs its P twin (same stage of the same chain).
Usage: check_reframe.py P_ROOT CAM_ROOT
Checks: episode / frame counts, video files byte-identical, every non-action column identical,
gripper channels identical, pose channels = frames.camera_rows_from_pose_rows(P rows, Y) with Y
from CAM_ROOT's meta/simgen.json (and = the sim's Y), stats; prints one JSON report."""
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from grabette_simgen.frames import camera_rows_from_pose_rows
from grabette_simgen.writer import _camera_Y


def table(root: Path) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet"))], ignore_index=True)
    return df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(p_root: Path, c_root: Path) -> dict:
    rep = {"P": str(p_root), "camera": str(c_root)}
    ip, ic = (json.loads((r / "meta/info.json").read_text()) for r in (p_root, c_root))
    rep["episodes"] = [ip["total_episodes"], ic["total_episodes"]]
    rep["frames"] = [ip["total_frames"], ic["total_frames"]]
    rep["info_equal_except_nothing"] = ip == ic
    vp = sorted(f.relative_to(p_root) for f in (p_root / "videos").rglob("*.mp4"))
    vc = sorted(f.relative_to(c_root) for f in (c_root / "videos").rglob("*.mp4"))
    rep["video_files"] = [len(vp), len(vc)]
    rep["videos_byte_identical"] = vp == vc and all(sha(p_root / f) == sha(c_root / f) for f in vp)
    tp, tc = table(p_root), table(c_root)
    rep["columns_equal"] = list(tp.columns) == list(tc.columns)
    other = {}
    for col in tp.columns:
        if col == "action":
            continue
        a, b = tp[col].to_numpy(), tc[col].to_numpy()
        if a.dtype == object:
            a, b = np.stack(a), np.stack(b)
        other[col] = bool(np.array_equal(a, b))
    rep["non_action_columns_identical"] = other
    ap, ac = np.stack(tp["action"].to_numpy()), np.stack(tc["action"].to_numpy())
    rep["gripper_identical"] = bool(np.array_equal(ap[:, 6:], ac[:, 6:]))
    sj = json.loads((c_root / "meta/simgen.json").read_text())
    Y = np.asarray(sj["camera_in_pose_frame"])
    rep["action_frame"] = [json.loads((p_root / "meta/simgen.json").read_text()).get("action_frame", "P (absent)"),
                           sj["action_frame"]]
    rep["Y_meta_vs_sim_maxabs"] = float(np.abs(Y - _camera_Y(sj)).max())
    rep["Y_t_mm"] = (Y[:3, 3] * 1e3).round(3).tolist()
    rep["Y_rotvec_deg"] = np.degrees(Rotation.from_matrix(Y[:3, :3]).as_rotvec()).round(3).tolist()
    want = camera_rows_from_pose_rows(ap[:, :6].astype(np.float64), Y)
    rep["pose_vs_fixed_transform_pos_max_mm"] = float(1e3 * np.abs(want[:, :3] - ac[:, :3]).max())
    rel = Rotation.from_rotvec(want[:, 3:6]).inv() * Rotation.from_rotvec(ac[:, 3:6].astype(np.float64))
    rep["pose_vs_fixed_transform_rot_max_deg"] = float(np.degrees(rel.magnitude().max()))
    rep["pose_change_pos_median_mm"] = float(1e3 * np.median(np.linalg.norm(ap[:, :3] - ac[:, :3], axis=1)))
    sp, sc = (json.loads((r / "meta/stats.json").read_text()) for r in (p_root, c_root))
    rep["stats_keys_equal"] = sorted(sp) == sorted(sc)
    for k in ("action_relative_meta",):
        if k in sp or k in sc:
            rep[k] = [sp.get(k), sc.get(k)]
    if "action" in sp:
        rep["stats_action_std"] = [np.round(sp["action"]["std"], 4).tolist(), np.round(sc["action"]["std"], 4).tolist()]
        rep["stats_obs_state_equal"] = sp.get("observation.state") == sc.get("observation.state")
    return rep


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
