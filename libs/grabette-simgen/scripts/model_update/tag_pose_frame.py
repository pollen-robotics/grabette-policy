"""S1 (#42) requirement 5: tag existing simgen datasets with their pose frame (N2's sidecar).

simgen always wrote the poses of the rig's pose frame P (frames.pose_from_root with the rig's
hand-eye correction): the same physical P as openarm_gripette_model.control_frame's (0.028 mm,
tests/test_model_update.py::test_simgen_P_is_the_arm_P). So a simgen dataset whose action frame is
P (meta/simgen.json "action_frame" absent or "P", rig "dcam_left") is tagged
meta/pose_frame.json {"pose_frame": "P"} (openarm_gripette_simu.pose_frames.write_pose_frame).
A camera-frame dataset (Task 28) is refused: its pose channels are the wrist camera's.
Only adds the sidecar; nothing else in the dataset is touched. Idempotent.

Usage: python tag_pose_frame.py DATASET_DIR...
"""
import json
import sys
from pathlib import Path

from openarm_gripette_simu.pose_frames import POSE_FRAME_FILE, write_pose_frame


def main():
    for root in map(Path, sys.argv[1:]):
        sj = json.loads((root / "meta" / "simgen.json").read_text())
        if sj.get("action_frame", "P") != "P" or sj.get("pose_frame") != "dcam_left":
            raise SystemExit(f"{root}: action frame {sj.get('action_frame', 'P')!r}, rig {sj.get('pose_frame')!r}: "
                             f"not a P dataset of the dcam_left rig, not tagged")
        f = root / POSE_FRAME_FILE
        if f.exists():
            assert json.loads(f.read_text())["pose_frame"] == "P", f
            print("already tagged", f)
            continue
        print("wrote", write_pose_frame(root, "P"))


if __name__ == "__main__":
    main()
