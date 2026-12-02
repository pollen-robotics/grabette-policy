"""`simgen ground` for a pick-only task (grab_coke_can): no engine change.

Two runtime substitutions, both needed by this dataset (see REPORT.md):
1. events: a demo without a release gets its last frame as the release (below);
2. clean -> orig episode mapping: compared on whole episodes (`match_episodes_exact`).

The real demos grab the can and lift it; the fingers never open again. The engine's event
detector (grounding.detect_events) needs a release after the grasp, so `simgen ground` rejects
every such episode ("release_before_grasp": the only downward crossing is the opening before
the grasp). This script runs the same extraction with one change: when the real episode has
no release, the release is its last frame (the demo ends holding the can). Every other rule
(threshold, debounce, lost-tracking window, the 80 % gate) is the engine's.

Usage (same arguments as `simgen ground`):
    MUJOCO_GL=cgl python ground_pick.py CLEAN --raw-repo R --orig-root ORIG --task T --out T/grounding.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from grabette_simgen import grounding as G
from grabette_simgen.spec import load_task

_detect = G.detect_events


def detect_pick_only(proximal, fps, thr_frac=G.THR_FRAC, debounce_s=G.DEBOUNCE_S, is_lost=None):
    """The engine's detect_events on the episode followed by a synthetic opening: a real
    release is kept; without one, the release is the last real frame."""
    x = np.asarray(proximal, dtype=float).ravel()
    n = len(x)
    pad = max(1, int(np.ceil(debounce_s * fps))) + 1
    xp = np.r_[x, np.full(pad, x.min())]            # fingers fully open after the end
    lp = None if is_lost is None else np.r_[np.asarray(is_lost, dtype=float).ravel(), np.zeros(pad)]
    ev = _detect(xp, fps, thr_frac, debounce_s, is_lost=lp)
    if isinstance(ev, G.Rejection):
        return ev
    return G.Events(ev.grasp, min(ev.release, n - 1), ev.thr)


def match_episodes_exact(cleaned, orig):
    """Original index of each cleaned episode: same length and identical actions (all frames).

    The engine's mapping (convert_to_jointspace.match_episodes) keys on (length, first frame)
    only. Here every episode starts at the re-anchored pose with the fingers at the same
    closed rest angle, so two originals of the same length share that key (clean episode 7)."""
    out = []
    for i, a in enumerate(cleaned):
        a = np.asarray(a, dtype=orig[0].dtype)
        cands = [j for j, o in enumerate(orig) if len(o) == len(a) and np.array_equal(o, a)]
        if len(cands) != 1:
            raise ValueError(f"cleaned episode {i}: {len(cands)} matching original episodes (expected 1)")
        out.append(cands[0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clean_root", type=Path)
    p.add_argument("--raw-repo", required=True)
    p.add_argument("--orig-root", type=Path, required=True)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    G.detect_events = detect_pick_only               # used by extract_grounding (module global)
    G._cvt().match_episodes = match_episodes_exact   # runtime patch only, the file is untouched
    gr = G.extract_grounding(a.clean_root, a.raw_repo, a.clean_root.parent, orig_root=a.orig_root,
                             spec=load_task(a.task), workers=a.workers)
    gr.to_json(a.out)
    print(gr.summary())
    print(f"-> {a.out}")
    if gr.kept_fraction < G.MIN_KEPT:
        print(f"FAIL: kept fraction {gr.kept_fraction:.0%} < {G.MIN_KEPT:.0%}")
        sys.exit(1)


if __name__ == "__main__":
    main()
