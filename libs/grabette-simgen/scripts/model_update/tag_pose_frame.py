"""S1 (#42) requirement 5: tag existing simgen datasets with their pose frame (N2's sidecar).

simgen wrote the poses of the RIG's pose frame (frames.pose_from_root with the rig's
correction). The tag is the rig's (grabette_simgen.rig.POSE_FRAME_TAG): "P" for "dcam_left" (its
pose frame is the arm's P to 0.028 mm, tests/test_model_update.py::test_simgen_P_is_the_arm_P),
"cad_oak_l" for "oak_l" (test_model_update::test_oak_l_rig_frame_is_cad_oak_l). A dataset is tagged
only when its rig is verifiable from its own meta/simgen.json (one "pose_frame" a known rig) and its
action frame is P (absent = P); camera-frame datasets (Task 28), datasets with mixed / unknown /
missing rigs are left untagged and listed. Only meta/pose_frame.json is added; nothing else in the
dataset is touched. Idempotent (an existing tag must agree).

Usage: python tag_pose_frame.py DATASET_DIR...      (prints one line per dataset: tagged / left, why)
"""
import json
import sys
from pathlib import Path

from openarm_gripette_simu.pose_frames import POSE_FRAME_FILE, write_pose_frame

import numpy as np

from grabette_simgen.rig import POSE_FRAME_TAG, rig_correction


def tag_for(root: Path) -> tuple[str | None, str]:
    """(tag or None, reason) of a simgen dataset from its own meta/simgen.json."""
    f = root / "meta" / "simgen.json"
    if not f.exists():
        return None, "no meta/simgen.json (not a simgen dataset)"
    sj = json.loads(f.read_text())
    if sj.get("action_frame", "P") != "P":
        return None, f"action frame {sj['action_frame']!r}: its pose channels are not the rig's pose frame"
    rig = sj.get("pose_frame")
    if not isinstance(rig, str):
        return None, f"rig not verifiable (meta/simgen.json pose_frame {rig!r})"
    if rig not in POSE_FRAME_TAG:
        return None, f"unknown rig {rig!r}"
    # the tag means "this rig's pose frame WITH today's correction" (rig_corrections.json): a dataset
    # written with another correction (an earlier hand-eye / per-device fit) is in another frame
    c = rig_correction(rig)
    for k in ("pose_origin_offset_m", "pose_origin_rotvec_deg"):
        if k not in sj or not np.allclose(sj[k], c[k], rtol=0, atol=1e-12):
            return None, f"rig {rig!r} but {k} {sj.get(k)} != today's {list(c[k])}: another pose frame"
    return POSE_FRAME_TAG[rig], f"rig {rig!r}, today's correction"


def main():
    for root in map(Path, sys.argv[1:]):
        tag, why = tag_for(root)
        f = root / POSE_FRAME_FILE
        if tag is None:
            print(f"left    {root}: {why}")
        elif f.exists():
            have = json.loads(f.read_text())["pose_frame"]
            assert have == tag, f"{f}: {have!r} != {tag!r}"
            print(f"already {root}: {tag} ({why})")
        else:
            write_pose_frame(root, tag)
            print(f"tagged  {root}: {tag} ({why})")


if __name__ == "__main__":
    main()
