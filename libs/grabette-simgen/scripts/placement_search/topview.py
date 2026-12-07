"""topview.py TRAJ.npz OUT.png NAME=tb,x,y,psi [NAME=...]: top view in the table reference frame L of the
robot base / pedestal for each placement over the episodes, with the cube / tray spawn poses; prints the
numbers (base in L, objects in the base frame). Needs matplotlib (`uv run --with matplotlib ...`).

L (per episode, = the real demos' level frame): origin = the table point straight below the gripper's
start pose, z up (table normal), x = its optical (pointing) axis projected on the table.
"""
import contextlib
import io
import json
import sys

from common import TASK, base_in_L, shoulder_z  # noqa: E402  (sets the MuJoCo / EGL env first)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402


def main():
    traj, out, *pl = sys.argv[1:]
    places = {p.split("=")[0]: tuple(float(v) for v in p.split("=")[1].split(",")) for p in pl}
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.runner import sample_episode
    from grabette_simgen.spec import load_task
    from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
    from openarm_gripette_simu.retarget import load_retarget_model
    spec = load_task(TASK)
    g = load_grounding(TASK, spec)
    sz = shoulder_z()
    with contextlib.redirect_stdout(io.StringIO()):
        m = load_retarget_model()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    gb = m.geom("pedestal_box").id
    box_c, box_h = d.geom_xpos[gb].copy(), m.geom_size[gb].copy()      # base frame (root at the origin)
    sh = d.xanchor[m.joint(ARM_JOINT_NAMES[0]).id].copy()
    z = np.load(traj)
    seeds = [int(k) for k in z.files]
    objs = {"cube": [], "tray": []}
    P0 = []
    for s in seeds:
        scene, _, _ = sample_episode(spec, g, s, g.rig)
        for o in objs:
            objs[o].append(scene.poses[o][:2])
        P0.append(scene.start_T_L[:3, 3])
    objs = {k: np.array(v) for k, v in objs.items()}
    res = {}
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = {0: "tab:blue", 1: "tab:orange", 2: "tab:purple"}
    for i, (name, cand) in enumerate(places.items()):
        B = np.array([base_in_L(z[str(s)][0], cand, sz) for s in seeds])
        yaw = np.degrees(np.arctan2(B[:, 1, 0], B[:, 0, 0]))
        sh_L = np.einsum("nij,j->ni", B[:, :3, :3], sh) + B[:, :3, 3]
        cube_B = np.array([np.linalg.solve(Bk, [*c, 0, 1])[:3] for Bk, c in zip(B, objs["cube"])])
        tray_B = np.array([np.linalg.solve(Bk, [*c, 0, 1])[:3] for Bk, c in zip(B, objs["tray"])])
        r = {"cand": cand, "base_xy_L_mean_m": B[:, :2, 3].mean(0).round(4).tolist(),
             "base_xy_L_std_m": B[:, :2, 3].std(0).round(4).tolist(),
             "base_z_L_m": round(float(B[:, 2, 3].mean()), 4),
             "base_yaw_L_deg_mean": round(float(yaw.mean()), 2), "base_yaw_L_deg_std": round(float(yaw.std()), 2),
             "shoulder_xy_L_mean_m": sh_L[:, :2].mean(0).round(4).tolist(),
             "shoulder_above_table_m": round(float(sh_L[:, 2].mean()), 4),
             "cube_in_base_mean_m": cube_B.mean(0).round(4).tolist(), "cube_in_base_std_m": cube_B.std(0).round(4).tolist(),
             "tray_in_base_mean_m": tray_B.mean(0).round(4).tolist(), "tray_in_base_std_m": tray_B.std(0).round(4).tolist()}
        res[name] = r
        c = colors[i]
        ax.scatter(B[:, 0, 3], B[:, 1, 3], s=6, color=c, alpha=0.4)
        # mean pedestal footprint and robot +x
        bm, ym = B[:, :2, 3].mean(0), np.radians(yaw.mean())
        Rm = np.array([[np.cos(ym), -np.sin(ym)], [np.sin(ym), np.cos(ym)]])
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * box_h[:2] + box_c[:2]
        fp = corners @ Rm.T + bm
        ax.plot(fp[:, 0], fp[:, 1], color=c, lw=2, label=f"{name}: pedestal (mean), base ({bm[0]:.3f}, {bm[1]:.3f}) m, yaw {yaw.mean():.1f} deg")
        ax.arrow(bm[0], bm[1], *(0.12 * Rm[:, 0]), color=c, width=0.004)
        ax.annotate("robot +x", bm + 0.13 * Rm[:, 0], color=c)
        ax.plot(*sh_L[:, :2].mean(0), marker="x", color=c, ms=10)
    ax.scatter(*objs["cube"].T, s=8, color="red", label="cube spawn")
    ax.scatter(*objs["tray"].T, s=8, color="green", label="tray spawn")
    P0 = np.array(P0)
    ax.scatter(P0[:, 0], P0[:, 1], s=6, color="k", marker="+", label="gripper start (P) xy")
    ax.arrow(0, 0, 0.1, 0, color="k", width=0.003)
    ax.plot(0, 0, "ko", ms=8)
    ax.annotate("L origin: table point below the\ngripper start, x = pointing dir.", (0.01, 0.02))
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x_L (m)")
    ax.set_ylabel("y_L (m)")
    ax.set_title(f"Top view, table reference frame L ({len(seeds)} episodes); x marks = shoulder pitch axis")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
