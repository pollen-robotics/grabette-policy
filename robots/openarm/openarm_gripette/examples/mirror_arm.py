#!/usr/bin/env python3
"""Live mirror: real OpenArm -> MuJoCo model. MOTORS OFF, move the arm by hand.

    uv run python examples/mirror_arm.py --can_port can1 --side left

Use it to check the joint directions, zeros and ranges of an arm against its
model (l_openarm / r_openarm) before commanding anything: move one joint by hand
and watch the model. A joint that turns the other way, or sits at a different
angle, is a finding about the model (or the firmware zero), not something to
correct here: there are deliberately no sign/offset knobs.

WHAT IT DOES ON THE BUS
    - Opens the CAN bus WITHOUT lerobot's handshake (the handshake sends ENABLE
      to every motor).
    - Sends DISABLE to every motor once, after you confirm you hold the arm (if
      a motor was still enabled, e.g. a server was killed, the arm drops).
    - Then only status requests ("refresh", which a disabled Damiao motor
      answers). No enable, no MIT command, no zeroing anywhere in this file.

The mapping motor -> model is the one the real server uses: driver joint_i is
model arm joint i-1 (names registry order), with the driver's joint_signs
(default +1) applied as in OpenArm7Follower.get_observation.

The viewer must run on the machine that has the CAN adapter (it needs a display).
"""
import argparse
import math
import time

# Motors that did not answer this cycle keep their previous value (lerobot's
# cache); a motor that never answered stops the script at startup.
RATE_HZ = 30.0


def driver_to_model(pos_deg, side, joint_sign):
    """{driver motor name: degrees} -> {model joint name: radians}.

    Pure (tested offline). `joint_sign(motor)` is OpenArm7Follower._joint_sign,
    so the model sees exactly the URDF-convention angle the server would see.
    """
    from openarm_gripette_model import names

    model_joints = names.arm_joints(side)
    return {model_joints[i]: math.radians(pos_deg[f"joint_{i + 1}"] * joint_sign(f"joint_{i + 1}"))
            for i in range(len(model_joints))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--can_port", required=True, help="SocketCAN interface of this arm (e.g. can0, can1)")
    ap.add_argument("--side", required=True, choices=["left", "right"])
    ap.add_argument("--rate_hz", type=float, default=RATE_HZ)
    args = ap.parse_args()

    # Hardware/viewer imports live here: importing this module touches nothing.
    import mujoco
    import mujoco.viewer
    import openarm_gripette_model as model_pkg

    from openarm_gripette.config_openarm7_follower import OpenArm7FollowerConfig
    from openarm_gripette.openarm7_follower import OpenArm7Follower

    side = "l" if args.side == "left" else "r"
    scene = model_pkg.OPENARM_LEFT_SCENE if side == "l" else model_pkg.OPENARM_RIGHT_SCENE
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)

    # Constructing the follower only builds the bus object; it does not open CAN.
    robot = OpenArm7Follower(OpenArm7FollowerConfig(
        port=args.can_port, side=args.side, can_interface="socketcan", cameras={}))
    bus = robot.bus
    motors = list(bus.motors)

    qadr = {}
    for j in driver_to_model({m: 0.0 for m in motors}, side, robot._joint_sign):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if jid < 0:
            raise SystemExit(f"{scene} has no joint {j!r}: model and names registry disagree")
        qadr[j] = model.jnt_qposadr[jid]

    print(f"model  {scene}")
    print(f"signs  { {m: robot._joint_sign(m) for m in motors} }")
    input("\nThe motors will be DISABLED. If one is still enabled the arm drops.\n"
          "Hold the arm (or make sure it can rest safely), then press Enter... ")

    bus.connect(handshake=False)   # no ENABLE frames
    try:
        bus.disable_torque()
        # First read per motor raises if a motor does not answer: never draw a
        # default (0 deg) for a joint we did not hear from.
        for m in motors:
            bus.read("Present_Position", m)
        print("\nMotors are off. Move the arm by hand and watch the model. "
              "Close the viewer or Ctrl-C to stop.\n")

        dt = 1.0 / args.rate_hz
        with mujoco.viewer.launch_passive(model, data) as viewer:
            last_print = 0.0
            while viewer.is_running():
                t0 = time.perf_counter()
                pos = bus.sync_read("Present_Position")      # refresh only
                q = driver_to_model(pos, side, robot._joint_sign)
                for j, a in qadr.items():
                    data.qpos[a] = q[j]
                mujoco.mj_forward(model, data)               # kinematics only
                viewer.sync()

                if time.perf_counter() - last_print > 0.5:
                    row = "  ".join(f"{j[2:]}={math.degrees(v):+7.1f}" for j, v in q.items())
                    print(f"\r deg  {row}", end="", flush=True)
                    last_print = time.perf_counter()
                slack = dt - (time.perf_counter() - t0)
                if slack > 0:
                    time.sleep(slack)
    except KeyboardInterrupt:
        pass
    finally:
        # disconnect() sends DISABLE again (never enable) and closes the bus.
        bus.disconnect(disable_torque=True)
    print("\nstopped; the motors were never enabled by this script")


if __name__ == "__main__":
    main()
