"""Task-local skill for grab_coke_can (loaded by spec.load_task before validation).

The real demos grab the can and lift it; they never put it down (no release). The engine
has `pick` (reach + close, ends holding at the grasp pose) and `place` (carry + release);
nothing lifts without placing. `lift` fills that gap without engine changes: after `pick`,
it replays the style demo's own hand motion from its lift-off to its end, re-anchored at
the sim grasp pose (the hand-can relation is fixed while held, so this is the demo's motion
in the can's frame). Fallback (no demo path, e.g. a SLAM glitch before the end): a straight
minimum-jerk lift of the demo's lift height.

Uses private helpers of skills.py (read-only reuse, same conventions as `place`).
"""

import numpy as np

from grabette_simgen.registry import register_skill
from grabette_simgen.skills import (_Chain, _eased, _half_height, _moved, _pose_T,
                                    _raise_clear, table_points_in_root)


@register_skill("lift")
def lift(scene_state, object: str, style) -> list:
    """Lift the object held by `pick` along the demo's post-lift-off path; ends at rest,
    still holding (the plan's final "open" waypoint lands on the last frame only)."""
    from grabette_simgen.writer import real_grip_to_sim   # lazy, as in skills.py
    T0 = np.asarray(scene_state.T_L, dtype=float)          # the grasp pose (end of pick)
    ch = _Chain(T0, scene_state.t, style)
    D = style.demo
    if D is not None and D.t[-1] > D.t_carry:
        ic = D.index(D.t_carry)
        t = np.asarray(D.t[ic:], dtype=float)
        W = T0 @ np.linalg.inv(D.T[ic]) @ D.T[ic:]         # demo motion, re-anchored at T0
        # keep the closed fingers and the held can above the table (as place's carry)
        q_sim = real_grip_to_sim(np.asarray(style.grasp_q_real, dtype=float)[None])[0]
        O = np.linalg.inv(T0) @ _pose_T(*scene_state.poses[object], z=_half_height(scene_state.objects[object]))
        bottom = np.array([[0.0, 0.0, -_half_height(scene_state.objects[object]), 1.0]])
        _raise_clear(W, table_points_in_root(*q_sim, scene_state.scene_xml))
        _raise_clear(W, (O @ bottom.T)[:3].T, 0.0)
        ch.follow(*_eased(T0, t, t[1:] - t[0], W[1:], True, True), "hold")
    else:
        ch.minjerk_moves([_moved(T0, [0.0, 0.0, style.lift_h])], "hold", style.carry_s)
    return ch.wps
