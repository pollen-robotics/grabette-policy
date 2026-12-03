"""Control-frame trajectories for the placement search (CPU only, no render).

  plan OUT.npz --seeds A:B | --seeds-of DATASET
      per seed, the CURRENT plan (what generation records) from the record start, as the eval's
      start="record" anchor (simeval_openarm._record_anchor).
  dataset OUT.npz DATASET --episodes N
      N evenly spaced episodes (as `simgen eval --replay --episodes N`) from their recorded actions,
      anchored on the current plan's record start: C_k = T_L_P0 A^-1 a_k X^-1 (as the replay eval).

Output: {seed: (N, 4, 4)} control frame (oak_l) in L at 10 Hz (common.STRIDE).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import STRIDE, TASK


def _setup():
    from grabette_simgen.embodiments.openarm import OpenArmEmbodiment
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.spec import load_task
    spec = load_task(TASK)
    g = load_grounding(TASK, spec)
    return spec, g, np.linalg.inv(OpenArmEmbodiment(g.rig).X)


def _record_start(spec, g, seed):
    """(plan, first record frame, T_L_P0) as simeval_openarm._record_anchor."""
    from grabette_simgen.frames import pose_from_root
    from grabette_simgen.runner import LEAD_TRIM_S, REST_V, plan_episode, sample_episode
    scene, _, style = sample_episode(spec, g, seed, g.rig)
    plan = plan_episode(spec, scene, style, g.rig.scene_xml)
    n = round(LEAD_TRIM_S * 30)
    p = np.array([plan.sample(k / 30)[0][:3, 3] for k in range(n + 1)])
    moving = np.flatnonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) * 30 >= REST_V)
    a = min(int(moving[0]), n) if len(moving) else n
    return plan, a, pose_from_root(plan.sample(a / 30)[0], *g.rig.pose_correction)


def from_plans(seeds):
    from grabette_simgen.frames import pose_from_root
    spec, g, Xinv = _setup()
    out = {}
    for s in seeds:
        plan, a, _ = _record_start(spec, g, s)
        T = np.array([plan.sample(t)[0] for t in np.arange(a / 30, plan.duration + 1e-9, STRIDE / 30)])
        out[str(s)] = pose_from_root(T, *g.rig.pose_correction) @ Xinv
    return out


def from_dataset(root: Path, n: int):
    from grabette_simgen.replay import evenly_spaced
    from grabette_simgen.simeval import dataset_episodes, world_from_action
    spec, g, Xinv = _setup()
    seeds, acts = dataset_episodes(root)
    out = {}
    for i in evenly_spaced(len(seeds), n):
        _, _, T_L_P0 = _record_start(spec, g, seeds[i])
        out[str(seeds[i])] = np.array([world_from_action(T_L_P0, a[:6]) for a in acts[i][::STRIDE]]) @ Xinv
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("out", type=Path)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--seeds", help="A:B (range)")
    g.add_argument("--seeds-of", type=Path, help="a simgen dataset: its meta/simgen.json seeds")
    b = sub.add_parser("dataset")
    b.add_argument("out", type=Path)
    b.add_argument("dataset", type=Path)
    b.add_argument("--episodes", type=int, default=100)
    args = p.parse_args()
    if args.cmd == "plan":
        if args.seeds:
            lo, hi = map(int, args.seeds.split(":"))
            seeds = list(range(lo, hi))
        else:
            seeds = json.loads((args.seeds_of / "meta/simgen.json").read_text())["seeds"]
        out = from_plans(seeds)
    else:
        out = from_dataset(args.dataset, args.episodes)
    np.savez_compressed(args.out, **out)
    print(f"{len(out)} trajectories -> {args.out}")


if __name__ == "__main__":
    main()
