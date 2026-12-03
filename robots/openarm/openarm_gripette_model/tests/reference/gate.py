"""Bit-identity gate of the #42 rename: OLD tree vs NEW tree, side by side.

Both revisions are extracted with `git archive` into sibling directories of
equal path length (`<tmp>/old`, `<tmp>/new`), LFS files restored from this
checkout after checking their sha256 against the pointer, and run in matched
fresh interpreters whose PYTHONPATH holds only that tree's packages. In each
tree, with THIS checkout's snapshot.py / ik_worker.py / runtime_diff.py:

  * snapshot.py   : FK (placo + MuJoCo), repo FK/IK, pedestal, scripted sim,
                    compiled-model summary;
  * runtime_diff.py: eval server (init, seeded reset, steps), GripperServicer,
                    mimic teleport, Grabette scene camera, reBot (renderer
                    stubbed).

Requirement: every array bit-identical (old mapped through RIGHT_ALIASES for
the snapshot; runtime outputs are keyed by role), summaries equal. Tolerated:
the ORDER of placo's fixed-frame list (urdfdom sorts sibling joints by name;
same sets, q vector order unchanged), and the server's in-process reset IK
(`ik_*` runtime keys) within IK_INPROCESS_ATOL, printed. Same revision twice
(`gate.py X X`) is a determinism self-test and must be fully bit-identical.

Why side by side and not against a stored reference: placo's IK result moves
by ~1e-11..1e-10 rad with its process environment, INCLUDING the checkout
path (measured, model and code unchanged). A stored reference is therefore
reproducible only from the path it was made in; two trees run in matched
environments are comparable anywhere. snapshot_before.{npz,json} stays as the
human-readable record (and the tolerant pytest regression uses it).

    python gate.py [OLD_REV [NEW_REV]]     # defaults: faaefc7 (pre-rename) 65cbbe8
Commit first: NEW_REV is a revision, not the working tree.
65cbbe8 is the last rename-only revision: the 2026-12-03 export (task N2)
changed the geometry on purpose, so the bit-identity gate cannot pass on later
revisions; their gate is model_diff.py (every difference explained).
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(HERE))
import snapshot  # noqa: E402
from openarm_gripette_model.names import RIGHT_ALIASES  # noqa: E402

PATHS = ["robots/openarm", "robots/rebot", "libs/gripette-core", "libs/gripette-sim"]
PKGS = ["libs/gripette-core", "libs/gripette-sim",
        "robots/openarm/openarm_gripette_model", "robots/openarm/openarm_gripette_simu",
        "robots/rebot/rebot_gripette", "robots/rebot/rebot_gripette_model",
        "robots/rebot/rebot_gripette_simu"]
TOOLS = ["snapshot.py", "ik_worker.py", "runtime_diff.py"]
REF_REL = "robots/openarm/openarm_gripette_model/tests/reference"
ORDER_ONLY = ("placo_frame_order", "repo_frame_order")
# Runtime keys prefixed "ik_" come from placo IK run inside the busy server
# process; that IK moves ~1e-12 with the process context (any code change
# shifts the heap), unlike the isolated IK of the snapshot, which is bitwise.
IK_INPROCESS_ATOL = 1e-9
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


def extract(rev: str, dest: Path) -> None:
    """`git archive` of rev into dest, LFS pointers replaced by this
    checkout's files (only if their sha256 matches the pointer's oid)."""
    tar = dest.with_suffix(".tar")
    subprocess.run(["git", "-C", str(REPO), "archive", "-o", str(tar), rev, *PATHS], check=True)
    dest.mkdir()
    with tarfile.open(tar) as t:
        t.extractall(dest, filter="data")
    tar.unlink()
    n = 0
    for f in dest.rglob("*"):
        if not f.is_file() or f.stat().st_size > 1024:
            continue
        head = f.read_bytes()
        if not head.startswith(LFS_HEADER):
            continue
        oid = next(line.split(b":", 1)[1].decode() for line in head.splitlines()
                   if line.startswith(b"oid sha256:"))
        src = REPO / f.relative_to(dest)
        if hashlib.sha256(src.read_bytes()).hexdigest() != oid:
            raise RuntimeError(f"LFS file {src} differs from {rev}'s pointer")
        shutil.copyfile(src, f)
        n += 1
    print(f"  {rev}: extracted, {n} LFS files restored")


def run_tree(tree: Path, out_dir: Path) -> None:
    (tree / REF_REL).mkdir(parents=True, exist_ok=True)
    for tool in TOOLS:   # the SAME tools in both trees
        shutil.copyfile(HERE / tool, tree / REF_REL / tool)
    env = dict(os.environ, OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(str(tree / p) for p in PKGS))
    ref = tree / REF_REL
    for cmd in ([sys.executable, str(ref / "snapshot.py"), str(out_dir / "snap")],
                [sys.executable, str(ref / "runtime_diff.py"), str(out_dir / "runtime.npz")]):
        subprocess.run(["nice", "-n", "10", *cmd], check=True, env=env, cwd=tree,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    old_rev = sys.argv[1] if len(sys.argv) > 1 else "faaefc7"
    new_rev = sys.argv[2] if len(sys.argv) > 2 else "65cbbe8"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        res = {}
        for tag, rev in (("old", old_rev), ("new", new_rev)):
            extract(rev, tmp / tag)
            (tmp / f"{tag}_out").mkdir()
            run_tree(tmp / tag, tmp / f"{tag}_out")
            res[tag] = (snapshot.load(tmp / f"{tag}_out" / "snap"),
                        dict(np.load(tmp / f"{tag}_out" / "runtime.npz")))
            print(f"  {rev}: snapshot + runtime done")
    (oa, os_), oruntime = res["old"]
    (na, ns), nruntime = res["new"]

    os_, ns = dict(os_), dict(ns)
    # Same revision twice = a determinism self-test: identity map.
    name_map = {} if old_rev == new_rev else RIGHT_ALIASES
    mapped = snapshot.map_names(os_, name_map)
    order_notes = []
    for k in ORDER_ONLY:
        if mapped[k] != ns[k]:
            order_notes.append(k)
        assert sorted(mapped[k]) == sorted(ns[k]), f"{k}: different SETS"
        os_[k] = ns[k] = "checked as a set"
    diffs = snapshot.compare(oa, os_, na, ns, name_map, atol=0.0)
    ik_notes = []
    for k in sorted(set(oruntime) | set(nruntime)):
        if k not in oruntime or k not in nruntime:
            diffs.append(f"runtime key only in one tree: {k}")
            continue
        a, b = oruntime[k], nruntime[k]
        if a.shape != b.shape:
            diffs.append(f"runtime {k}: shape {a.shape} -> {b.shape}")
        elif a.tobytes() != b.tobytes():
            d = float(np.max(np.abs(a - b)))
            # In-process IK (the server's seeded reset): process-context noise
            # only, so a tolerance, and the value is reported.
            if k.startswith("ik_") and d <= IK_INPROCESS_ATOL:
                ik_notes.append(f"{k}: max |d| = {d:.3g}")
            else:
                diffs.append(f"runtime {k}: max |d| = {d:.3g}")
    print(f"{old_rev} vs {new_rev}: {len(na)} snapshot arrays, {len(nruntime)} runtime arrays")
    print(f"order-only differences (same sets): {order_notes or 'none'}")
    print(f"in-process IK (tolerance {IK_INPROCESS_ATOL:g}): {ik_notes or 'bit-identical'}")
    if diffs:
        print("GATE FAILED:")
        for d in diffs:
            print("  ", d)
        sys.exit(1)
    print("GATE PASSED: every snapshot and runtime array bit-identical (in-process IK "
          "within tolerance, listed above), summaries equal (old mapped through the name map)")


if __name__ == "__main__":
    main()
