#!/usr/bin/env python3
"""Rename the OpenArm model to side-prefixed names (issue #42). Names only.

Rewrites robot.urdf and robot.xml IN PLACE through names.RIGHT_ALIASES:
  * name-carrying attributes only: name, link (URDF parent/child), joint
    (URDF mimic, MJCF actuator), joint1/joint2 (MJCF equality);
  * the exporter's structural comments: `<!-- Link X -->`,
    `<!-- Frame X ... -->`, `<!-- Joint from X to Y -->`.
Everything else is byte-for-byte untouched: geometry, inertias, axes, signs,
limits, mesh/material names (CAD part names, e.g. a mesh `distal_soft_tip`
keeps its name while the BODY becomes r_distal_part), `<!-- Part X -->`
comments, the default class and the robot name.

Idempotent: on an already-renamed file no old name matches, nothing changes.
Run after any re-export that still produces the old names:
    python rename_openarm.py
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from openarm_gripette_model.names import RIGHT_ALIASES  # noqa: E402

MODEL_DIR = HERE / "openarm_gripette_model" / "openarm_right"
FILES = [MODEL_DIR / "robot.urdf", MODEL_DIR / "robot.xml"]
MAP_JSON = MODEL_DIR / "rename_map.json"

_ATTR = re.compile(r'(\s(?:name|link|joint|joint1|joint2)=")([^"]*)(")')
_LINK_FRAME = re.compile(r"(<!-- (?:Link|Frame) )(\S+)")
_JOINT_FROM = re.compile(r"(<!-- Joint from )(\S+)( to )(\S+)")


def _r(name: str) -> str:
    return RIGHT_ALIASES.get(name, name)


def rename_text(text: str) -> str:
    text = _ATTR.sub(lambda m: m.group(1) + _r(m.group(2)) + m.group(3), text)
    text = _LINK_FRAME.sub(lambda m: m.group(1) + _r(m.group(2)), text)
    text = _JOINT_FROM.sub(
        lambda m: m.group(1) + _r(m.group(2)) + m.group(3) + _r(m.group(4)), text)
    return text


def write_map():
    """rename_map.json: the COMPLETE old->new list (to reproduce in Onshape;
    `gripette_cam` excepted, it is injected at load, not exported)."""
    MAP_JSON.write_text(json.dumps(RIGHT_ALIASES, indent=1) + "\n")


def main():
    write_map()
    for f in FILES:
        old = f.read_text()
        new = rename_text(old)
        f.write_text(new)
        n = sum(a != b for a, b in zip(old.splitlines(), new.splitlines()))
        print(f"{f.name}: {n} lines changed")


if __name__ == "__main__":
    main()
