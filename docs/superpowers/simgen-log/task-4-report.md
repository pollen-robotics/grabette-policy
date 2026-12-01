# Task 4 report: Predicates

Implemented predicates.py: inside, on_top, lifted, released, settled, grasped + evaluate_success (registry dispatch; bare-value form passes value as first positional arg). Replaces Task 1 stubs.
SceneIndex gained object_specs, spawn_z, gripper_bodies, finger_tip_geoms (filled in build_scene via getattr defaults); Embodiment protocol declares gripper_root_body / finger_tip_geoms.

Tests: tests/test_predicates.py (inside centre/outside wall/above rim, lifted, settled, on_top negatives, degenerate no-gripper released/grasped, evaluate_success dispatch + bare value + plugin predicate, SceneIndex gripper fields incl. a real contact grasped/released case with a synthetic gripper body).
RED: ImportError evaluate_success. GREEN: full simgen suite 40 passed; ruff clean.

Notes/concerns:
- Predicates need mj_forward before evaluation (documented in module docstring).
- `inside` uses the object COM (xipos) vs container top rect from TraySpec (box containers also supported); z band 0 < z < height in container frame.
- `lifted` compares body-origin z to spawn_z (world z at build).
- `on_top` = contact with support + COM above support's highest geom AABB top; positive on_top case is not tested (only negatives); to firm up in a later task.
- `settled` linear speed via mj_objectVelocity (world frame).
- Gripper contact tests with the real gripper deferred to Task 5.

## Fix round 1
evaluate_success: all() now over every call; repeated names keyed name, name#2, ...; unknown predicate raises KeyError listing registered names. Added tests: repeated predicate not masked, unknown predicate, yawed-container inside, positive on_top (fixed pedestal box). Command: uv run ... pytest libs/grabette-simgen/tests -q -> 44 passed; ruff clean.
