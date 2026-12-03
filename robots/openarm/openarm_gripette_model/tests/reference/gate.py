"""Bit-identity gate of the #42 rename: snapshot now vs snapshot_before.

Builds the snapshot of the CURRENT tree in this (fresh) process, maps the
before-snapshot through names.RIGHT_ALIASES, and requires every array to be
bit-identical (atol=0) and the model summary equal. The IK part runs in its
own minimal interpreter (ik_worker.py): placo's IK depends on its process
environment at the 1e-11 level.

snapshot_before was produced by this same snapshot.py run on the PRE-rename
tree (commit faaefc7 = 309f158 model and code, extracted with `git archive`,
code put first on sys.path).

    python gate.py [OUT_PREFIX]   # optional: also save the after-snapshot
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import snapshot  # noqa: E402
from openarm_gripette_model.names import RIGHT_ALIASES  # noqa: E402

# urdfdom keeps a link's child joints in a std::map (sorted by joint NAME), so
# pinocchio's frame list is ordered by name among siblings: renaming the
# fixed frame joints reorders `placo_frame_order` (only fixed frames move; the
# q vector, `placo_joint_order`, is checked strictly). Compared as sets here.
ORDER_ONLY = ("placo_frame_order", "repo_frame_order")


def main():
    before_a, before_s = snapshot.load(HERE / "snapshot_before")
    after_a, after_s = snapshot.build()
    if len(sys.argv) > 1:
        snapshot.save(sys.argv[1], after_a, after_s)
    mapped = snapshot.map_names(before_s, RIGHT_ALIASES)
    order_notes = []
    before_s, after_s = dict(before_s), dict(after_s)
    for k in ORDER_ONLY:
        if mapped[k] != after_s[k]:
            order_notes.append(k)
        assert sorted(mapped[k]) == sorted(after_s[k]), f"{k}: different SETS"
        before_s[k] = after_s[k] = "checked as a set"
    diffs = snapshot.compare(before_a, before_s, after_a, after_s, RIGHT_ALIASES, atol=0.0)
    print(f"arrays compared: {len(after_a)}")
    print(f"order-only differences (same sets): {order_notes or 'none'}")
    if diffs:
        print("GATE FAILED:")
        for d in diffs:
            print("  ", d)
        sys.exit(1)
    print("GATE PASSED: every array bit-identical, summary equal (through the name map)")


if __name__ == "__main__":
    main()
